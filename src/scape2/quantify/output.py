"""Legacy-equivalent downstream assembly; no model fitting or new UMI rules."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
import copy
import csv
import fcntl
import gc
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import tempfile

ASSIGNMENT_FIELDS=('pas_id','posterior','noise_posterior','assignment','assignment_rule','unassigned_reason')
COUNT_COLUMNS=['region','cell_barcode','pas_id','direct_r1_count','r2_assigned_count','total_count','hard_umi_count','expected_umi_count']
QUANT_COLUMNS=['pas_id','direct_r1_count','r2_assigned_count','total_count']
SHARD_FORMAT_VERSION = 2
SHARD_CHUNK_SIZE = 10_000
_LOCK_FILENAME = ".scape2_merge.lock"
_JOURNAL_FILENAME = ".scape2_publish_journal.json"
_STAGING_DIRNAME = "_merge_staging"
_READ_CHUNK_BYTES = 65536
_COUNT_BATCH_SIZE = 10_000
_STAGING_OWNER = ".scape2_staging_owner"
_MERGE_ARTIFACTS = frozenset({
    "pas_candidates.tsv", "pas_candidates_all.tsv", "r1_seed_audit.tsv", "region_qc.tsv",
    "pas_quantification.tsv", "molecule_assignments.tsv.gz", "read_pas_assignments.tsv.gz",
    "cell_pas_counts.tsv.gz", "pasite.csv.gz", "pas_candidates_scored.tsv", "pas_usage.tsv",
    "deeppasta", "run_summary.json",
})


def present(v):return v is not None and not (isinstance(v,float) and math.isnan(v))


def assemble_region(region,frame,read_rows,candidates,components,seeds,seed_audit,z,options,contribution_sink=None):
    """Apply native interval/argmax rules, then exact-key molecule contributions."""
    hard=defaultdict(int);direct=defaultdict(int);r2=defaultdict(int);expected=defaultdict(float);members=[];n_pas=len(candidates)
    retained=[c for c in components if c['candidate_status']=='retained']
    assert len(retained)==n_pas
    for i,row in enumerate(frame):
        p=z[i];best=max(range(len(p)),key=p.__getitem__);prob=float(p[best]);ranked=sorted(p,reverse=True);margin=ranked[0]-ranked[1] if len(ranked)>1 else ranked[0];reason=''
        if row['tier']!='R2-only' and present(row['direct_pas']):
            eligible=[k for k,(c,a) in enumerate(zip(candidates,retained)) if c['source']=='R1-direct' and a.get('assignment_interval_start') is not None and a.get('assignment_interval_end') is not None and float(a['assignment_interval_start'])<=float(row['direct_pas'])<=float(a['assignment_interval_end'])]
            assigned=bool(eligible);rule='r1_cdf_valley_interval'
            if eligible:best=min(eligible,key=lambda k:abs(float(row['direct_pas'])-candidates[k]['position']));prob=float(p[best])
            else:reason='no_cdf_pas_interval'
        elif row['tier']=='R2-only' and options['assignment_mode']=='high-confidence':
            assigned=best<n_pas and prob>=options['min_posterior'] and margin>=options.get('min_posterior_margin',.2);rule='r2_posterior_and_margin'
            if best<n_pas and not assigned:reason='ambiguous_r2_assignment'
        else:assigned=best<n_pas;rule='r1_interval' if row['tier']!='R2-only' else 'argmax_pas'
        members.append(dict(row,pas_id=candidates[best]['pas_id'] if assigned else 'UNASSIGNED',posterior=prob,noise_posterior=float(p[n_pas]),assignment='assigned' if assigned else 'unassigned',assignment_rule=rule,unassigned_reason=reason))
        if assigned:
            hard[(row['cb'],best)]+=1
            (r2 if row['tier']=='R2-only' else direct)[(row['cb'],best)]+=1
        for k in range(n_pas):expected[(row['cb'],k)]+=float(p[k])
        if contribution_sink is not None:contribution_sink.append(dict(qname=row['qname'],cell=row['cb'],gene=row['gene'],UMI=row['umi'],best_index=best,assigned=bool(assigned),tier=row['tier'],hard=[int(assigned and j==best) for j in range(n_pas)],soft=list(map(float,p[:n_pas])),noise=float(p[n_pas]),unassigned=int(not assigned)))
    by_key={(m['cb'],m['gene'],m['umi']):m for m in members};reads=[]
    for raw in read_rows:
        read=copy.deepcopy(raw);member=by_key.get(tuple(read.pop('molecule_key')))
        if member is None:continue
        reads.append(dict(read_id=read.pop('qname'),**read,**{k:member[k] for k in ASSIGNMENT_FIELDS}))
    relations=Counter(r['relation'] for r in read_rows if r['relation']!='missing')
    if relations:
        mode,count=relations.most_common(1)[0];frac=count/sum(relations.values());orientation=mode if frac>=.8 else 'ambiguous'
    else:orientation='unknown';frac=0.
    return dict(region=region,status='ok',n=len(frame),candidates=copy.deepcopy(candidates),molecules=members,reads=reads,all_candidates=copy.deepcopy(components),seed_audit=copy.deepcopy(seed_audit),hard_counts=dict(hard),hard_direct_counts=dict(direct),hard_r2_counts=dict(r2),expected_counts=dict(expected),qc=dict(r1_orientation_observed=orientation,r1_orientation_fraction=frac,n_direct_a=sum(r['tier']=='Direct-A' for r in frame),n_direct_b=sum(r['tier']=='Direct-B' for r in frame),n_r2_only=sum(r['tier']=='R2-only' for r in frame),n_reads_reported=len(reads),cell_barcode_filter='none',n_candidates_pre_filter=len(components),n_candidates_retained=n_pas,n_r1_seeds=len(seeds),n_r1_seeds_pruned=sum(s['seed_status']=='model_pruned' for s in seed_audit),n_unassigned=sum(m['assignment']=='unassigned' for m in members)))


def complete_region(audit,options,contribution_sink=None):
    r=audit['result']
    if r['status']!='ok':return copy.deepcopy(r)
    frame=[dict(row) for row in r['molecules']]
    # P2F numerics permit equivalent floats; native all-present endpoint columns
    # are integer columns. Restore their exact raw representation for serialization.
    raw={row['qname']:row for row in audit['input_rows']}
    for field in ('endpoint_clip','direct_pas'):
        if all(type(row[field]) is int for row in audit['input_rows']):
            for row in frame:row[field]=raw[row['qname']][field]
    return assemble_region(r['region'],frame,audit['read_rows'],r['candidates'],r['all_candidates'],audit['seeds'],r['seed_audit'],audit['posterior']['retained'],options,contribution_sink)


def quantify_region(case):
    """Real frozen-input API: existing region inference followed by native counts."""
    from .region import infer_region
    return complete_region(infer_region(case),case['options'])


def _write_table(path,rows,columns=None,sep='\t'):
    path=Path(path);columns=list(columns) if columns is not None else list(dict.fromkeys(k for row in rows for k in row))
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',newline='') as f:
        writer=csv.writer(f,delimiter=sep,lineterminator='\n')
        if not columns:f.write('\n');return
        writer.writerow(columns);floating=set()
        for key in columns:
            values=[r.get(key) for r in rows];known=[v for v in values if present(v)]
            if known and all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in known) and (any(isinstance(v,float) for v in values) or any(not present(v) for v in values)):floating.add(key)
        for row in rows:
            writer.writerow(['' if not present(row.get(k)) else str(float(row[k])) if k in floating else row[k] for k in columns])


def _identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _stat_identity(path):
    return _identity(Path(path).lstat())


def _shard_path(path):
    path = Path(path)
    return path.parent.resolve() / path.name


def _canonical_identities(identities):
    if identities is None:
        return None
    return {str(_shard_path(path)): tuple(identity) for path, identity in identities.items()}


def _require_identity(path, identities, actual):
    if identities is not None and identities.get(str(path)) != actual:
        raise RuntimeError(f"{path}: shard stat identity missing or changed")


def _check_open_shard(path, raw, expected):
    identity = _identity(os.fstat(raw.fileno()))
    if identity != _stat_identity(path) or (expected is not None and identity != expected):
        raise RuntimeError(f"{path}: shard stat identity changed")
    return identity


def _atomic_write_text(path, text):
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def _file_lock(path, *, shared=False):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o666)
    try:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        yield
    finally:
        # Closing releases flock. The stable inode must remain available to other openers.
        os.close(fd)


@contextmanager
def outdir_lock(outdir):
    """Acquire a non-blocking exclusive flock on the output directory's stable lock."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    with _file_lock(out / _LOCK_FILENAME):
        yield out / _LOCK_FILENAME


@contextmanager
def shard_directory_locks(shard_paths, *, shared=False):
    parents = sorted({_shard_path(path).parent for path in shard_paths})
    with ExitStack() as stack:
        for parent in parents:
            # A sibling lock keeps its inode even when cleanup removes the empty shard directory.
            if parent.parent.exists():
                lock = parent.with_name(f".{parent.name}.scape2_shards.lock")
                stack.enter_context(_file_lock(lock, shared=shared))
        yield


class _HashingReader:
    """File wrapper computing SHA-256 over raw compressed bytes read."""

    def __init__(self, raw):
        self._raw = raw
        self._hasher = hashlib.sha256()

    def read(self, size=-1):
        data = self._raw.read(size)
        if data:
            self._hasher.update(data)
        return data

    def readinto(self, buf):
        n = self._raw.readinto(buf)
        if n:
            self._hasher.update(memoryview(buf)[:n])
        return n

    def readable(self):
        return True

    def readline(self, size=-1):
        data = self._raw.readline(size)
        if data:
            self._hasher.update(data)
        return data

    def hexdigest(self):
        return self._hasher.hexdigest()

    def drain_and_hexdigest(self):
        while True:
            chunk = self._raw.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            self._hasher.update(chunk)
        return self._hasher.hexdigest()


def _load_record_zero(handle):
    reader = _HashingReader(handle)
    record = pickle.load(reader)
    return record, reader.hexdigest()


def _verify_gzip_eof(gz_handle, path):
    """Consume remaining decompressed bytes in bounded chunks; reject trailing payload."""
    trailing = gz_handle.read(_READ_CHUNK_BYTES)
    if trailing:
        raise ValueError(f"{path}: unexpected trailing decompressed bytes after shard end")


def _validate_nonneg_int(value, label, path):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{path}: invalid {label}: {value!r}")
    return value


def _validate_finite_count(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"non-numeric count value for {label}: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite count value for {label}: {value!r}")
    return fval


def write_region_shard(result, path, *, chunk_size=SHARD_CHUNK_SIZE):
    """Persist one region result as a V2 chunked gzip-pickle shard."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_molecules = "molecules" in result
    has_reads = "reads" in result
    molecules = result.get("molecules", []) if has_molecules else []
    reads = result.get("reads", []) if has_reads else []
    meta = {k: v for k, v in result.items() if k not in ("molecules", "reads")}
    header = {
        "__shard_format__": SHARD_FORMAT_VERSION,
        "meta": meta,
        "n_molecules": len(molecules),
        "n_reads": len(reads),
        "has_molecules": has_molecules,
        "has_reads": has_reads,
    }
    with shard_directory_locks([path], shared=True):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb") as handle:
                pickle.dump(header, handle, protocol=pickle.HIGHEST_PROTOCOL)
                for i in range(0, len(molecules), chunk_size):
                    pickle.dump(("molecules", molecules[i:i + chunk_size]), handle, protocol=pickle.HIGHEST_PROTOCOL)
                for i in range(0, len(reads), chunk_size):
                    pickle.dump(("reads", reads[i:i + chunk_size]), handle, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(
                    ("end", {"n_molecules": len(molecules), "n_reads": len(reads)}),
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp, path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


def load_region_shard(path):
    """Load one V2 chunked or legacy V1 single-pickle shard with EOF verification."""
    path = Path(path)
    with gzip.open(path, "rb") as handle:
        first = pickle.load(handle)
        if isinstance(first, dict) and "__shard_format__" in first:
            version = first["__shard_format__"]
            if version != SHARD_FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported shard format version {version!r}")
            n_mol_expected = _validate_nonneg_int(first.get("n_molecules"), "n_molecules", path)
            n_reads_expected = _validate_nonneg_int(first.get("n_reads"), "n_reads", path)
            molecules = []
            reads = []
            stage = "molecules"
            saw_end = False
            while True:
                try:
                    rec = pickle.load(handle)
                except EOFError as exc:
                    raise ValueError(f"{path}: truncated V2 shard missing end sentinel") from exc
                if not isinstance(rec, tuple) or len(rec) != 2:
                    raise ValueError(f"{path}: malformed V2 shard record")
                kind, payload = rec
                if kind == "molecules":
                    if stage != "molecules" or not isinstance(payload, list):
                        raise ValueError(f"{path}: out-of-order or invalid molecules chunk")
                    molecules.extend(payload)
                elif kind == "reads":
                    if stage not in ("molecules", "reads") or not isinstance(payload, list):
                        raise ValueError(f"{path}: out-of-order or invalid reads chunk")
                    stage = "reads"
                    reads.extend(payload)
                elif kind == "end":
                    if not isinstance(payload, dict):
                        raise ValueError(f"{path}: malformed end sentinel payload")
                    if payload.get("n_molecules") != n_mol_expected or payload.get("n_reads") != n_reads_expected:
                        raise ValueError(f"{path}: end sentinel totals disagree with shard header")
                    saw_end = True
                    break
                else:
                    raise ValueError(f"{path}: unknown V2 shard record type {kind!r}")
            if not saw_end or len(molecules) != n_mol_expected or len(reads) != n_reads_expected:
                raise ValueError(f"{path}: V2 shard record counts do not match header")
            _verify_gzip_eof(handle, path)
            result = dict(first["meta"])
            if first.get("has_molecules", True) or molecules:
                result["molecules"] = molecules
            if first.get("has_reads", True) or reads:
                result["reads"] = reads
            return result
        if not isinstance(first, dict) or "region" not in first or "status" not in first:
            raise ValueError(f"{path}: unrecognized shard payload")
        _verify_gzip_eof(handle, path)
        return first


def _read_shard_meta(path, expected_identities=None):
    """Pass-1 reader: loads only V2 Record 0 (never assignments); V1 fallback frees assignments."""
    path = Path(path)
    with path.open("rb") as raw:
        stat_before = _check_open_shard(path, raw, None)
        _require_identity(path, expected_identities, stat_before)
        raw_hasher = _HashingReader(raw)
        with gzip.GzipFile(fileobj=raw_hasher, mode="rb") as handle:
            first, meta_sha = _load_record_zero(handle)
            if isinstance(first, dict) and "__shard_format__" in first:
                version = first["__shard_format__"]
                if version != SHARD_FORMAT_VERSION:
                    raise ValueError(f"{path}: unsupported shard format version {version!r}")
                meta = first.get("meta")
                if not isinstance(meta, dict) or "region" not in meta or "status" not in meta:
                    raise ValueError(f"{path}: malformed V2 shard header")
                n_mol = _validate_nonneg_int(first.get("n_molecules"), "n_molecules", path)
                n_reads = _validate_nonneg_int(first.get("n_reads"), "n_reads", path)
                _check_open_shard(path, raw, stat_before)
                return {
                    "version": 2,
                    "meta": meta,
                    "region": meta["region"],
                    "status": meta["status"],
                    "n_molecules": n_mol,
                    "n_reads": n_reads,
                    "meta_sha256": meta_sha,
                    "stat": stat_before,
                    "file_sha256": None,
                }
            if not isinstance(first, dict) or "region" not in first or "status" not in first:
                raise ValueError(f"{path}: unrecognized shard payload")
            _verify_gzip_eof(handle, path)
        file_sha = raw_hasher.drain_and_hexdigest()
        _check_open_shard(path, raw, stat_before)
    meta = {k: v for k, v in first.items() if k not in ("molecules", "reads")}
    n_mol = len(first.get("molecules", []))
    n_reads = len(first.get("reads", []))
    del first
    gc.collect()
    return {
        "version": 1,
        "meta": meta,
        "region": meta["region"],
        "status": meta["status"],
        "n_molecules": n_mol,
        "n_reads": n_reads,
        "meta_sha256": meta_sha,
        "stat": stat_before,
        "file_sha256": file_sha,
    }


def _iter_shard_assignments(path, info, *, verify_file_sha=False):
    """Stream validated ``('molecules'|'reads', chunk)`` tuples for one shard.

    Enforces Pass-1 metadata digest identity, cross-pass compressed-file SHA-256
    identity, V2 record ordering and totals, zero trailing decompressed bytes,
    and full gzip CRC32/ISIZE validation.
    """
    path = Path(path)
    with path.open("rb") as raw:
        _check_open_shard(path, raw, info["stat"])
        raw_hasher = _HashingReader(raw)
        with gzip.GzipFile(fileobj=raw_hasher, mode="rb") as handle:
            first, meta_sha = _load_record_zero(handle)
            if meta_sha != info["meta_sha256"]:
                raise RuntimeError(f"{path}: shard metadata changed since Pass 1")
            if isinstance(first, dict) and "__shard_format__" in first:
                if info["version"] != 2 or first["__shard_format__"] != SHARD_FORMAT_VERSION:
                    raise ValueError(f"{path}: shard version changed or unsupported")
                n_mol_expected = info["n_molecules"]
                n_reads_expected = info["n_reads"]
                mol_seen = 0
                reads_seen = 0
                stage = "molecules"
                saw_end = False
                is_ok = info["status"] == "ok"
                while True:
                    try:
                        rec = pickle.load(handle)
                    except EOFError as exc:
                        raise ValueError(f"{path}: truncated V2 shard missing end sentinel") from exc
                    if not isinstance(rec, tuple) or len(rec) != 2:
                        raise ValueError(f"{path}: malformed V2 shard record")
                    kind, payload = rec
                    if kind == "molecules":
                        if stage != "molecules" or not isinstance(payload, list):
                            raise ValueError(f"{path}: out-of-order or invalid molecules chunk")
                        mol_seen += len(payload)
                        if is_ok and payload:
                            yield "molecules", payload
                    elif kind == "reads":
                        if stage not in ("molecules", "reads") or not isinstance(payload, list):
                            raise ValueError(f"{path}: out-of-order or invalid reads chunk")
                        stage = "reads"
                        reads_seen += len(payload)
                        if is_ok and payload:
                            yield "reads", payload
                    elif kind == "end":
                        if not isinstance(payload, dict):
                            raise ValueError(f"{path}: malformed end sentinel payload")
                        if payload.get("n_molecules") != n_mol_expected or payload.get("n_reads") != n_reads_expected:
                            raise ValueError(f"{path}: end sentinel totals disagree with shard header")
                        saw_end = True
                        break
                    else:
                        raise ValueError(f"{path}: unknown V2 shard record type {kind!r}")
                if not saw_end or mol_seen != n_mol_expected or reads_seen != n_reads_expected:
                    raise ValueError(f"{path}: V2 shard counts ({mol_seen}, {reads_seen}) != header ({n_mol_expected}, {n_reads_expected})")
                _verify_gzip_eof(handle, path)
            else:
                if info["version"] != 1 or not isinstance(first, dict) or "region" not in first or "status" not in first:
                    raise ValueError(f"{path}: shard format changed or unrecognized")
                mols = first.get("molecules", [])
                reads = first.get("reads", [])
                _verify_gzip_eof(handle, path)
                if info["status"] == "ok":
                    if mols:
                        yield "molecules", mols
                    if reads:
                        yield "reads", reads
                del first, mols, reads
                gc.collect()
        file_sha = raw_hasher.drain_and_hexdigest()
        _check_open_shard(path, raw, info["stat"])
    if info["file_sha256"] is None:
        if verify_file_sha:
            raise RuntimeError(f"{path}: missing baseline file digest before verification pass")
        info["file_sha256"] = file_sha
    elif file_sha != info["file_sha256"]:
        raise RuntimeError(f"{path}: shard compressed digest changed between passes")


class _TableSchemaTracker:
    """O(n_columns) exact equivalent of _write_table()'s column & float inference."""

    def __init__(self):
        self.columns_order = {}
        self.n_rows = 0
        self.known_count = Counter()
        self.non_numeric = set()
        self.has_float = set()

    def observe(self, row):
        self.n_rows += 1
        for k, v in row.items():
            if k not in self.columns_order:
                self.columns_order[k] = None
            if present(v):
                self.known_count[k] += 1
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    self.non_numeric.add(k)
                elif isinstance(v, float):
                    self.has_float.add(k)

    def finalize(self):
        columns = list(self.columns_order)
        floating = set()
        for key in columns:
            kc = self.known_count.get(key, 0)
            if kc > 0 and key not in self.non_numeric and (key in self.has_float or kc < self.n_rows):
                floating.add(key)
        return columns, floating


def _transform_assignment_row(row, region, *, is_molecule, deeppasta_enabled, retained):
    if not deeppasta_enabled:
        return row
    out = dict(row, region=region) if is_molecule else dict(row)
    if out["assignment"] == "assigned" and (out["region"], out["pas_id"]) not in retained:
        out.update(
            pre_deeppasta_pas_id=out["pas_id"],
            pas_id="UNASSIGNED",
            assignment="unassigned",
            unassigned_reason="deeppasta_filtered_pas",
        )
    return out


def _format_table_row(row, columns, floating):
    return [
        "" if not present(row.get(k)) else str(float(row[k])) if k in floating else row[k]
        for k in columns
    ]


def _remove_path(path):
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def cleanup_region_shards(shard_paths, *, expected_identities=None, _locks_held=False):
    """Delete only supplied shards whose recorded identities still match."""
    paths = [_shard_path(path) for path in shard_paths]
    identities = _canonical_identities(expected_identities)
    with nullcontext() if _locks_held else shard_directory_locks(paths):
        for path in paths:
            if not os.path.lexists(path):
                continue
            if identities is not None and identities.get(str(path)) != _stat_identity(path):
                continue
            path.unlink(missing_ok=True)
        for parent in dict.fromkeys(path.parent for path in paths):
            try:
                parent.rmdir()
            except OSError:
                pass


def write_outputs(results,outdir,assignment_mode,*,deeppasta=None):
    """Preserve native logical schemas/order and default missing/rounding rules.

    ``results`` may be a list or a one-pass iterator (P3 shard merge).
    """
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    candidates=[];components=[];seeds=[];molecules=[];reads=[];qc=[]
    counts={k:defaultdict(float) for k in ('hard_counts','hard_direct_counts','hard_r2_counts','expected_counts')}
    n_regions=0;n_ok=0
    for r in results:
        n_regions+=1
        if r.get('status')=='ok':n_ok+=1
        qc.append(dict(region=r['region'],status=r['status'],n_molecules=r.get('n',0),**r.get('qc',{})))
        components.extend(r.get('all_candidates',[]));seeds.extend(r.get('seed_audit',[]))
        if r['status']!='ok':continue
        candidates.extend(r['candidates']);reads.extend(r['reads'])
        if deeppasta is not None:
            molecules.extend(dict(m, region=r['region']) for m in r['molecules'])
        else:
            molecules.extend(r['molecules'])
        for name,target in counts.items():
            for (cb,k),value in r[name].items():target[(r['region'],cb,k)]+=value
    if deeppasta is not None:
        from scape2.deeppasta import score_candidates
        scores = score_candidates(candidates, out, deeppasta)
        for c in candidates:
            c["deeppasta_prob"] = scores[c["pas_id"]]
            c["deeppasta_pass"] = c["deeppasta_prob"] >= deeppasta["threshold"]
        _write_table(out / "pas_candidates_scored.tsv", candidates)
        before = len(candidates)
        candidates = [c for c in candidates if c["deeppasta_pass"]]
        retained = {(c["region"], c["pas_id"]) for c in candidates}
        retained_indices = {(c["region"], c["pas_index"]) for c in candidates}
        for c in components:
            if c["candidate_status"] == "retained" and (c["region"], c["pas_id"]) not in retained:
                c.update(candidate_status="pruned", prune_reason="deeppasta")
        for row in molecules + reads:
            if row["assignment"] == "assigned" and (row["region"], row["pas_id"]) not in retained:
                row.update(pre_deeppasta_pas_id=row["pas_id"], pas_id="UNASSIGNED",
                           assignment="unassigned", unassigned_reason="deeppasta_filtered_pas")
        for name, table in counts.items():
            counts[name] = {key: value for key, value in table.items()
                            if (key[0], key[2]) in retained_indices}
        kept_per_region = Counter(c["region"] for c in candidates)
        rejected_per_region = Counter(m["region"] for m in molecules
                                      if m.get("unassigned_reason") == "deeppasta_filtered_pas")
        for row in qc:
            if row["status"] == "ok":
                row["n_candidates_retained"] = kept_per_region[row["region"]]
                row["n_unassigned"] += rejected_per_region[row["region"]]
                if not row["n_candidates_retained"]:
                    row["status"] = "deeppasta_no_pas"
        n_ok = sum(row["status"] == "ok" for row in qc)
    for name,rows in [('pas_candidates.tsv',candidates),('pas_candidates_all.tsv',components),('r1_seed_audit.tsv',seeds),('molecule_assignments.tsv.gz',molecules),('read_pas_assignments.tsv.gz',reads),('region_qc.tsv',qc)]:_write_table(out/name,rows)
    candidate_map={(c['region'],c['pas_index']):c for c in candidates};matrix_ids={}
    for key,c in candidate_map.items():
        beta=c.get('beta');b='NA' if not present(beta) else str(int(beta)) if float(beta).is_integer() else f'{float(beta):g}'
        matrix_ids[key]=f"{c['chrom']}:{c['position']}:{b}:{c['strand']}"
    hard=counts['hard_counts'];expected=counts['expected_counts'];count_rows=[]
    for region,cb,k in sorted(set(hard)|set(expected)):
        key=(region,cb,k);value=hard.get(key,0.)
        count_rows.append(dict(region=region,cell_barcode=cb,pas_id=candidate_map[(region,k)]['pas_id'],hard_umi_count=value,direct_r1_count=counts['hard_direct_counts'].get(key,0.),r2_assigned_count=counts['hard_r2_counts'].get(key,0.),total_count=value,expected_umi_count=expected.get(key,0.),pas_matrix_id=matrix_ids[(region,k)]))
    cell_columns = COUNT_COLUMNS
    if deeppasta is not None:
        from scape2.deeppasta import add_usage
        _write_table(out / "pas_usage.tsv", add_usage(count_rows, candidates),
                     ["region", "pas_id", "hard_umi_count", "usage"])
        cell_columns = COUNT_COLUMNS + ["usage"]
    _write_table(out/'cell_pas_counts.tsv.gz',count_rows,cell_columns)
    quant={};matrix=defaultdict(float);cells=set()
    for row in count_rows:
        q=quant.setdefault(row['pas_id'],dict(pas_id=row['pas_id'],direct_r1_count=0.,r2_assigned_count=0.,total_count=0.))
        for key in QUANT_COLUMNS[1:]:q[key]+=row[key]
        matrix[(row['pas_matrix_id'],row['cell_barcode'])]+=row['hard_umi_count'];cells.add(row['cell_barcode'])
    _write_table(out/'pas_quantification.tsv',[quant[k] for k in sorted(quant)],QUANT_COLUMNS)
    cells=sorted(cells);matrix_rows=[];integral=all(float(v).is_integer() for v in matrix.values())
    for pas in sorted({k[0] for k in matrix}):matrix_rows.append(dict(pas_id=pas,**{cb:int(matrix.get((pas,cb),0.)) if integral else matrix.get((pas,cb),0.) for cb in cells}))
    _write_table(out/'pasite.csv.gz',matrix_rows,['pas_id']+cells,sep=',')
    summary=dict(regions=n_regions,regions_ok=n_ok,pas_candidates=len(candidates),molecules=len(molecules),pas_candidates_pre_filter=len(components),r1_seeds=len(seeds),r1_seeds_pruned=sum(s.get('seed_status')=='model_pruned' for s in seeds),reads_reported=len(reads),assignment_mode=assignment_mode)
    if deeppasta is not None:
        summary["deeppasta"] = dict(input_pas=before, retained_pas=len(candidates),
                                   removed_pas=before-len(candidates),
                                   threshold=deeppasta["threshold"], species=deeppasta["species"],
                                   unassigned_molecules=sum(rejected_per_region.values()))
    (out/'run_summary.json').write_text(json.dumps(summary,indent=2))
    return summary


def _open_counts_db(db_path):
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-16384")
    conn.execute(
        """
        CREATE TABLE counts (
            region TEXT NOT NULL,
            cb TEXT NOT NULL,
            pas_index INTEGER NOT NULL,
            hard REAL NOT NULL DEFAULT 0.0,
            hard_direct REAL NOT NULL DEFAULT 0.0,
            hard_r2 REAL NOT NULL DEFAULT 0.0,
            expected REAL NOT NULL DEFAULT 0.0,
            in_hard INTEGER NOT NULL DEFAULT 0,
            in_expected INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (region, cb, pas_index)
        ) WITHOUT ROWID
        """
    )
    return conn


def _insert_shard_counts(conn, region, meta):
    for source, column, presence in (
        ("hard_counts", "hard", "in_hard"),
        ("hard_direct_counts", "hard_direct", None),
        ("hard_r2_counts", "hard_r2", None),
        ("expected_counts", "expected", "in_expected"),
    ):
        columns = f", {presence}" if presence else ""
        values = ", 1" if presence else ""
        updates = f", {presence} = 1" if presence else ""
        statement = (
            f"INSERT INTO counts(region, cb, pas_index, {column}{columns}) VALUES (?, ?, ?, ?{values}) "
            f"ON CONFLICT(region, cb, pas_index) DO UPDATE SET {column} = {column} + excluded.{column}{updates}"
        )
        rows = (
            (region, cb, int(k), _validate_finite_count(v, source))
            for (cb, k), v in meta[source].items()
        )
        while batch := list(itertools.islice(rows, _COUNT_BATCH_SIZE)):
            conn.executemany(statement, batch)


def _open_matrix_db(db_path):
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-16384")
    conn.execute(
        """
        CREATE TABLE matrix (
            pas_matrix_id TEXT NOT NULL,
            cb TEXT NOT NULL,
            val REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (pas_matrix_id, cb)
        ) WITHOUT ROWID
        """
    )
    return conn


def _read_publish_journal(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"invalid merge journal: {path}")
    journal = json.loads(path.read_text(encoding="utf-8"))
    entries = journal.get("entries") if isinstance(journal, dict) else None
    if not isinstance(entries, list) or any(
        not isinstance(name, str) or name not in _MERGE_ARTIFACTS for name in entries
    ):
        raise ValueError(f"invalid merge journal entries: {path}")
    return journal


def _owned_staging(out):
    stage = out / _STAGING_DIRNAME
    if os.path.lexists(stage):
        marker = stage / _STAGING_OWNER
        if (
            stage.is_symlink() or not stage.is_dir()
            or marker.is_symlink() or not marker.is_file()
            or marker.read_text(encoding="utf-8") != _STAGING_OWNER
        ):
            raise FileExistsError(f"refusing to remove unowned staging path: {stage}")
    return stage


def _cleanup_uncommitted_attempt(out):
    stage = _owned_staging(out)
    journal_path = out / _JOURNAL_FILENAME
    if os.path.lexists(journal_path):
        journal = _read_publish_journal(journal_path)
        identities = journal.get("entry_identities", {})
        published = [name for name in journal["entries"] if os.path.lexists(out / name)]
        for name in published:
            if tuple(identities.get(name, ())) != _stat_identity(out / name):
                raise FileExistsError(f"refusing to remove unowned published path: {out / name}")
        for name in published:
            _remove_path(out / name)
        journal_path.unlink()
    if stage.exists():
        shutil.rmtree(stage)


def _finish_merge_cleanup(out, shard_paths, expected_identities):
    journal_path = out / _JOURNAL_FILENAME
    summary_path = out / "run_summary.json"
    if summary_path.is_symlink() or not summary_path.is_file() or not os.path.lexists(journal_path):
        raise FileExistsError(f"merge already committed: {summary_path}")
    journal = _read_publish_journal(journal_path)
    inventory = journal.get("cleanup_shards")
    if not isinstance(inventory, dict) or set(inventory) != {str(path) for path in shard_paths}:
        raise FileExistsError(f"merge already committed: {summary_path}")
    identities = _canonical_identities(inventory)
    if expected_identities is not None and identities != expected_identities:
        raise RuntimeError("committed merge shard identities do not match the requested inventory")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    stage = _owned_staging(out)
    cleanup_region_shards(shard_paths, expected_identities=identities, _locks_held=True)
    if stage.exists():
        shutil.rmtree(stage)
    journal_path.unlink()
    return summary


def _write_outputs_from_shards_locked(
    shard_paths, out, assignment_mode, *, cleanup, deeppasta, expected_identities, _out_identities
):
    if os.path.lexists(out / "run_summary.json"):
        if cleanup:
            return _finish_merge_cleanup(out, shard_paths, expected_identities)
        raise FileExistsError(f"merge already committed: {out / 'run_summary.json'}")
    _cleanup_uncommitted_attempt(out)

    stage = out / _STAGING_DIRNAME
    tmp_stage = Path(tempfile.mkdtemp(prefix=f".{_STAGING_DIRNAME}.", dir=out))
    try:
        (tmp_stage / _STAGING_OWNER).write_text(_STAGING_OWNER, encoding="utf-8")
        os.replace(tmp_stage, stage)
    except Exception:
        shutil.rmtree(tmp_stage, ignore_errors=True)
        raise
    db_path = stage / "_counts.sqlite"
    matrix_db_path = stage / "_matrix.sqlite"
    conn = None
    matrix_conn = None
    publish_started = False

    try:
        conn = _open_counts_db(db_path)
        candidates = []
        components = []
        seeds = []
        qc = []
        shard_infos = []
        n_regions = 0
        n_ok = 0

        # Pass 1: read metadata only (V2 Record 0) and stream counts into SQLite in shard order.
        for idx, path in enumerate(shard_paths):
            info = _read_shard_meta(path, expected_identities)
            r = info.pop("meta")
            shard_infos.append(info)
            n_regions += 1
            if r.get("status") == "ok":
                n_ok += 1
            qc.append(dict(region=r["region"], status=r["status"], n_molecules=r.get("n", 0), **r.get("qc", {})))
            components.extend(r.get("all_candidates", []))
            seeds.extend(r.get("seed_audit", []))
            if r["status"] != "ok":
                del r
                continue
            candidates.extend(r["candidates"])
            region = r["region"]
            _insert_shard_counts(conn, region, r)
            del r
            if (idx + 1) % 1000 == 0:
                conn.commit()
        conn.commit()

        deeppasta_enabled = deeppasta is not None
        retained = set()
        retained_indices = set()
        before = len(candidates)
        if deeppasta_enabled:
            from scape2.deeppasta import score_candidates
            scores = score_candidates(candidates, stage, deeppasta)
            for c in candidates:
                c["deeppasta_prob"] = scores[c["pas_id"]]
                c["deeppasta_pass"] = c["deeppasta_prob"] >= deeppasta["threshold"]
            _write_table(stage / "pas_candidates_scored.tsv", candidates)
            candidates = [c for c in candidates if c["deeppasta_pass"]]
            retained = {(c["region"], c["pas_id"]) for c in candidates}
            retained_indices = {(c["region"], c["pas_index"]) for c in candidates}
            for c in components:
                if c["candidate_status"] == "retained" and (c["region"], c["pas_id"]) not in retained:
                    c.update(candidate_status="pruned", prune_reason="deeppasta")

        # Pass 2a: stream chunks for exact post-DeepPASTA schema, float flags,
        # rejected_per_region counts, and full gzip EOF + compressed SHA-256 verification.
        mol_tracker = _TableSchemaTracker()
        read_tracker = _TableSchemaTracker()
        rejected_per_region = Counter()
        for path, info in zip(shard_paths, shard_infos):
            region = info["region"]
            for kind, chunk in _iter_shard_assignments(path, info, verify_file_sha=False):
                if kind == "molecules":
                    for raw_row in chunk:
                        row = _transform_assignment_row(
                            raw_row, region, is_molecule=True,
                            deeppasta_enabled=deeppasta_enabled, retained=retained,
                        )
                        mol_tracker.observe(row)
                        if deeppasta_enabled and row.get("unassigned_reason") == "deeppasta_filtered_pas":
                            rejected_per_region[row["region"]] += 1
                else:
                    for raw_row in chunk:
                        row = _transform_assignment_row(
                            raw_row, region, is_molecule=False,
                            deeppasta_enabled=deeppasta_enabled, retained=retained,
                        )
                        read_tracker.observe(row)
        mol_columns, mol_floating = mol_tracker.finalize()
        read_columns, read_floating = read_tracker.finalize()

        if deeppasta_enabled:
            kept_per_region = Counter(c["region"] for c in candidates)
            for row in qc:
                if row["status"] == "ok":
                    row["n_candidates_retained"] = kept_per_region[row["region"]]
                    row["n_unassigned"] += rejected_per_region[row["region"]]
                    if not row["n_candidates_retained"]:
                        row["status"] = "deeppasta_no_pas"
            n_ok = sum(row["status"] == "ok" for row in qc)

        # Pass 2b: stream-write molecule_assignments.tsv.gz and read_pas_assignments.tsv.gz,
        # re-verifying metadata digest + compressed SHA-256 on every shard.
        mol_path = stage / "molecule_assignments.tsv.gz"
        read_path = stage / "read_pas_assignments.tsv.gz"
        with gzip.open(mol_path, "wt", newline="") as mf, gzip.open(read_path, "wt", newline="") as rf:
            mol_writer = csv.writer(mf, delimiter="\t", lineterminator="\n")
            read_writer = csv.writer(rf, delimiter="\t", lineterminator="\n")
            if mol_columns:
                mol_writer.writerow(mol_columns)
            else:
                mf.write("\n")
            if read_columns:
                read_writer.writerow(read_columns)
            else:
                rf.write("\n")
            for path, info in zip(shard_paths, shard_infos):
                region = info["region"]
                for kind, chunk in _iter_shard_assignments(path, info, verify_file_sha=True):
                    if kind == "molecules" and not mol_columns or kind == "reads" and not read_columns:
                        continue
                    if kind == "molecules":
                        for raw_row in chunk:
                            row = _transform_assignment_row(
                                raw_row, region, is_molecule=True,
                                deeppasta_enabled=deeppasta_enabled, retained=retained,
                            )
                            mol_writer.writerow(_format_table_row(row, mol_columns, mol_floating))
                    else:
                        for raw_row in chunk:
                            row = _transform_assignment_row(
                                raw_row, region, is_molecule=False,
                                deeppasta_enabled=deeppasta_enabled, retained=retained,
                            )
                            read_writer.writerow(_format_table_row(row, read_columns, read_floating))

        for name, rows in (
            ("pas_candidates.tsv", candidates),
            ("pas_candidates_all.tsv", components),
            ("r1_seed_audit.tsv", seeds),
            ("region_qc.tsv", qc),
        ):
            _write_table(stage / name, rows)

        # Count & matrix streaming via SQLite (bounded RAM).
        candidate_map = {(c["region"], c["pas_index"]): c for c in candidates}
        matrix_ids = {}
        for key, c in candidate_map.items():
            beta = c.get("beta")
            b = "NA" if not present(beta) else str(int(beta)) if float(beta).is_integer() else f"{float(beta):g}"
            matrix_ids[key] = f"{c['chrom']}:{c['position']}:{b}:{c['strand']}"

        cell_columns = COUNT_COLUMNS + ["usage"] if deeppasta_enabled else COUNT_COLUMNS
        totals = {}
        pooled = {}
        quant = {}
        matrix_batch = []
        matrix_conn = _open_matrix_db(matrix_db_path)
        cursor = conn.execute(
            "SELECT region, cb, pas_index, hard, hard_direct, hard_r2, expected "
            "FROM counts WHERE in_hard = 1 OR in_expected = 1 "
            "ORDER BY region, cb, pas_index"
        )
        with gzip.open(stage / "cell_pas_counts.tsv.gz", "wt", newline="") as cf:
            cwriter = csv.writer(cf, delimiter="\t", lineterminator="\n")
            cwriter.writerow(cell_columns)
            for (region, cb), grp in itertools.groupby(cursor, key=lambda rec: (rec[0], rec[1])):
                group_rows = []
                for rec in grp:
                    _, _, k, hard_val, direct_val, r2_val, exp_val = rec
                    if deeppasta_enabled and (region, k) not in retained_indices:
                        continue
                    group_rows.append((k, float(hard_val), float(direct_val), float(r2_val), float(exp_val)))
                if not group_rows:
                    continue
                denom = 0
                if deeppasta_enabled:
                    for _, hard_val, _, _, _ in group_rows:
                        denom = denom + hard_val
                for k, hard_val, direct_val, r2_val, exp_val in group_rows:
                    pas_id = candidate_map[(region, k)]["pas_id"]
                    pas_matrix_id = matrix_ids[(region, k)]
                    if deeppasta_enabled:
                        totals[region] = totals.get(region, 0) + hard_val
                        pooled[(region, pas_id)] = pooled.get((region, pas_id), 0) + hard_val
                        usage_str = "" if not denom else str(float(hard_val / denom))
                        cwriter.writerow([
                            region, cb, pas_id,
                            str(direct_val), str(r2_val), str(hard_val),
                            str(hard_val), str(exp_val), usage_str,
                        ])
                    else:
                        cwriter.writerow([
                            region, cb, pas_id,
                            str(direct_val), str(r2_val), str(hard_val),
                            str(hard_val), str(exp_val),
                        ])
                    q = quant.setdefault(
                        pas_id,
                        dict(pas_id=pas_id, direct_r1_count=0.0, r2_assigned_count=0.0, total_count=0.0),
                    )
                    q["direct_r1_count"] += direct_val
                    q["r2_assigned_count"] += r2_val
                    q["total_count"] += hard_val
                    matrix_batch.append((pas_matrix_id, cb, hard_val))
                if len(matrix_batch) >= 20_000:
                    matrix_conn.executemany(
                        "INSERT INTO matrix(pas_matrix_id, cb, val) VALUES (?, ?, ?) "
                        "ON CONFLICT(pas_matrix_id, cb) DO UPDATE SET val = val + excluded.val",
                        matrix_batch,
                    )
                    matrix_conn.commit()
                    matrix_batch.clear()
        if matrix_batch:
            matrix_conn.executemany(
                "INSERT INTO matrix(pas_matrix_id, cb, val) VALUES (?, ?, ?) "
                "ON CONFLICT(pas_matrix_id, cb) DO UPDATE SET val = val + excluded.val",
                matrix_batch,
            )
            matrix_conn.commit()
            matrix_batch.clear()

        conn.close()
        conn = None
        db_path.unlink(missing_ok=True)

        if deeppasta_enabled:
            usage_rows = [
                dict(
                    region=c["region"],
                    pas_id=c["pas_id"],
                    hard_umi_count=pooled.get((c["region"], c["pas_id"]), 0),
                    usage=(
                        pooled.get((c["region"], c["pas_id"]), 0) / totals[c["region"]]
                        if totals.get(c["region"])
                        else None
                    ),
                )
                for c in candidates
            ]
            _write_table(stage / "pas_usage.tsv", usage_rows, ["region", "pas_id", "hard_umi_count", "usage"])

        _write_table(stage / "pas_quantification.tsv", [quant[k] for k in sorted(quant)], QUANT_COLUMNS)

        # Stream pasite.csv.gz one PAS row at a time.
        cells = [row[0] for row in matrix_conn.execute("SELECT DISTINCT cb FROM matrix ORDER BY cb")]
        integral = True
        for (val,) in matrix_conn.execute("SELECT val FROM matrix"):
            if not float(val).is_integer():
                integral = False
                break
        with gzip.open(stage / "pasite.csv.gz", "wt", newline="") as pf:
            pwriter = csv.writer(pf, delimiter=",", lineterminator="\n")
            pwriter.writerow(["pas_id"] + cells)
            if cells:
                cell_idx = {cb: i for i, cb in enumerate(cells)}
                zero_val = "0" if integral else "0.0"
                mcursor = matrix_conn.execute("SELECT pas_matrix_id, cb, val FROM matrix ORDER BY pas_matrix_id, cb")
                for pas, grp in itertools.groupby(mcursor, key=lambda rec: rec[0]):
                    row_vals = [zero_val] * len(cells)
                    for _, cb, val in grp:
                        row_vals[cell_idx[cb]] = str(int(val)) if integral else str(float(val))
                    pwriter.writerow([pas] + row_vals)

        matrix_conn.close()
        matrix_conn = None
        matrix_db_path.unlink(missing_ok=True)

        summary = dict(
            regions=n_regions,
            regions_ok=n_ok,
            pas_candidates=len(candidates),
            molecules=mol_tracker.n_rows,
            pas_candidates_pre_filter=len(components),
            r1_seeds=len(seeds),
            r1_seeds_pruned=sum(s.get("seed_status") == "model_pruned" for s in seeds),
            reads_reported=read_tracker.n_rows,
            assignment_mode=assignment_mode,
        )
        if deeppasta_enabled:
            summary["deeppasta"] = dict(
                input_pas=before,
                retained_pas=len(candidates),
                removed_pas=before - len(candidates),
                threshold=deeppasta["threshold"],
                species=deeppasta["species"],
                unassigned_molecules=sum(rejected_per_region.values()),
            )
        _atomic_write_text(stage / "run_summary.json", json.dumps(summary, indent=2))

        # Atomic publication with ownership journal; run_summary.json published LAST.
        publish_names = sorted(p.name for p in stage.iterdir() if p.name not in {"run_summary.json", _STAGING_OWNER})
        all_owned = publish_names + ["run_summary.json"]
        for name in all_owned:
            if name not in _MERGE_ARTIFACTS:
                raise ValueError(f"unexpected staged artifact: {name}")
            if os.path.lexists(out / name):
                raise FileExistsError(f"refusing to overwrite unowned existing path: {out / name}")
        verified_identities = {str(path): info["stat"] for path, info in zip(shard_paths, shard_infos)}
        journal_path = out / _JOURNAL_FILENAME
        journal = {
            "entries": all_owned,
            "entry_identities": {name: _stat_identity(stage / name) for name in all_owned},
        }
        if cleanup:
            journal["cleanup_shards"] = verified_identities
        _atomic_write_text(journal_path, json.dumps(journal, indent=2) + "\n")
        publish_started = True
        for name in all_owned:
            os.replace(stage / name, out / name)
        if cleanup:
            cleanup_region_shards(shard_paths, expected_identities=verified_identities, _locks_held=True)
        shutil.rmtree(stage)
        journal_path.unlink()
    except Exception:
        for handle in (matrix_conn, conn):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        if not publish_started and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise

    if _out_identities is not None:
        _out_identities.update(verified_identities)
    return summary


def write_outputs_from_shards(
    shard_paths,
    outdir,
    assignment_mode,
    *,
    cleanup=True,
    deeppasta=None,
    expected_identities=None,
    _lock_held=False,
    _out_identities=None,
):
    """Stream shard outputs or finish interrupted cleanup of an already committed merge."""
    out = Path(outdir)
    paths = [_shard_path(path) for path in shard_paths]
    identities = _canonical_identities(expected_identities)
    if _lock_held:
        return _write_outputs_from_shards_locked(
            paths, out, assignment_mode, cleanup=cleanup, deeppasta=deeppasta,
            expected_identities=identities, _out_identities=_out_identities,
        )
    with outdir_lock(out), shard_directory_locks(paths):
        if os.path.lexists(out / "_pending_run_meta.json"):
            raise RuntimeError(f"refusing direct merge into runner-owned directory: {out}; use resume_finalization()")
        return _write_outputs_from_shards_locked(
            paths, out, assignment_mode, cleanup=cleanup, deeppasta=deeppasta,
            expected_identities=identities, _out_identities=_out_identities,
        )
