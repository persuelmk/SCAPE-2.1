import json

import pysam
import pytest

from scape2 import cli


def header_bam(path, *commands):
    header = {
        "SQ": [{"SN": "1", "LN": 1000}],
        "PG": [{"ID": f"STAR.{i}", "PN": "STAR", "CL": cmd}
               for i, cmd in enumerate(commands)],
    }
    with pysam.AlignmentFile(path, "wb", header=header):
        pass
    return path


def star_command(clip=90):
    return ("STAR --readFilesIn 'a 1.fq' b.fq 'a 1.fq' --soloType CB_UMI_Complex "
            f"--soloBarcodeMate 0 --soloStrand Reverse --clip5pNbases {clip} 0")


@pytest.mark.parametrize("clip", [72, 87, 90])
def test_recognizes_clip_from_star_header(tmp_path, clip):
    bam = header_bam(tmp_path / "input.bam", star_command(clip))
    opts = cli.celescope_r1_options(bam)
    assert opts["r1_known_terminal_clip"] == clip
    assert opts["r1_orientation"] == "opposite"
    assert opts["r1_structure_policy"] == "if-present"


@pytest.mark.parametrize("commands", [
    (),
    (star_command().replace("--soloStrand Reverse", "--soloStrand Forward"),),
    (star_command().replace("b.fq 'a 1.fq'", "b.fq c.fq"),),
    (star_command(), star_command(87)),
    (star_command(), "STAR --readFilesIn r2.fq r1.fq"),
])
def test_unrecognized_or_conflicting_star_headers(tmp_path, commands):
    assert cli.celescope_r1_options(header_bam(tmp_path / "input.bam", *commands)) == {}


def test_single_bam_auto_r1_and_overrides(tmp_path, monkeypatch):
    detected = []

    def run(inputs, out, options, cores, seed):
        detected.append(options)
        assert inputs.bam_r1 == inputs.bam_r2
        return dict(summary={}, wall_seconds=0)
    monkeypatch.setattr(cli, "run", run)
    bam = header_bam(tmp_path / "input.bam", star_command())
    opts = tmp_path / "opts.json"
    opts.write_text(json.dumps(dict(r1_known_terminal_clip=84, r1_orientation="same", min_pa_gap=27)))
    args = ["quantify", "--regions", "unused.tsv", "--bam", str(bam), "--out", "unused"]
    assert cli.main(args) == 0
    assert detected[-1]["r1_known_terminal_clip"] == 90
    assert detected[-1]["r1_structure_policy"] == "if-present"
    assert cli.main(args + ["--options-json", str(opts),
                            "--r1-orientation", "opposite", "--r1-structure-policy", "require"]) == 0
    assert detected[-1]["min_pa_gap"] == 27
    assert detected[-1]["r1_known_terminal_clip"] == 84
    assert detected[-1]["r1_orientation"] == "opposite"
    assert detected[-1]["r1_structure_policy"] == "require"



def test_unpaired_single_bam_retains_r2_evidence(tmp_path):
    from scape2.config import DEFAULTS
    from scape2.quantify.region import read_evidence

    bam = tmp_path / "single.bam"
    header = {"SQ": [{"SN": "1", "LN": 1000}]}
    with pysam.AlignmentFile(bam, "wb", header=header) as f:
        for name, flag in (("unpaired", 0), ("R1", 65)):
            read = pysam.AlignedSegment(f.header)
            read.query_name = name
            read.flag = flag
            read.reference_id = 0
            read.reference_start = 100
            read.mapping_quality = 60
            read.cigarstring = "50M"
            read.query_sequence = "A" * 50
            read.set_tags([("CB", "CELL"), ("UB", "UMI"), ("GX", "GENE")])
            f.write(read)
    pysam.index(str(bam))
    rows, _, _ = read_evidence({
        "region": "1\t90\t200\t+", "tag": "CB,UB",
        "bam_r1": bam, "bam_r2": bam,
        "options": dict(DEFAULTS, paired_bam_mode=True),
    })
    assert [(row["qname"], row["tier"]) for row in rows] == [("unpaired", "R2-only")]
