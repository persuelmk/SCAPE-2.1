import gzip
import pysam
import pytest

from scape2 import cli
from scape2.prepare import extract_regions, prepare


def test_terminal_exons_merge_by_strand_and_keep_coordinates(tmp_path):
    gtf = tmp_path / "a.gtf"
    gtf.write_text("""1\ts\texon\t100\t200\t.\t+\t.\tgene_type "protein_coding"; transcript_id "a";
1\ts\texon\t300\t400\t.\t+\t.\tgene_type "protein_coding"; transcript_id "a";
1\ts\texon\t850\t900\t.\t+\t.\tgene_type "protein_coding"; transcript_id "b";
1\ts\texon\t360\t420\t.\t-\t.\tgene_type "protein_coding"; transcript_id "c";
""")
    out = tmp_path / "regions.tsv"
    assert prepare(gtf, out) == 2
    assert out.read_text().splitlines() == ["1\t300\t900\t+", "1\t360\t420\t-"]


def test_gencode_and_ensembl_formats_including_lncrna_and_mito(tmp_path):
    # Mix GENCODE (gene_type, lncRNA, chrM, versioned IDs, reversed minus-strand exons)
    # and Ensembl (gene_biotype, lincRNA/antisense, gene/transcript fallback, MT)
    gtf = tmp_path / "mixed.gtf.gz"
    content = """##description: GENCODE + Ensembl synthetic test
chr1\tHAVANA\texon\t1000\t1200\t.\t+\t.\tgene_id "ENSG0001.1"; transcript_id "ENST0001.1"; gene_type "protein_coding"; transcript_type "protein_coding"; exon_number 1;
chr1\tHAVANA\texon\t2000\t2500\t.\t+\t.\tgene_id "ENSG0001.1"; transcript_id "ENST0001.1"; gene_type "protein_coding"; transcript_type "protein_coding"; exon_number 2;
chr1\tHAVANA\texon\t5000\t5300\t.\t-\t.\tgene_id "ENSG0002.2"; transcript_id "ENST0002.1"; gene_type "lncRNA"; transcript_type "lncRNA"; exon_number 1;
chr1\tHAVANA\texon\t3500\t3900\t.\t-\t.\tgene_id "ENSG0002.2"; transcript_id "ENST0002.1"; gene_type "lncRNA"; transcript_type "lncRNA"; exon_number 2;
chr1\tHAVANA\texon\t7000\t7500\t.\t+\t.\tgene_id "ENSG0003.1"; transcript_id "ENST0003.1"; gene_type "protein_coding"; transcript_type "retained_intron";
chrM\tENSEMBL\texon\t100\t200\t.\t+\t.\tgene_id "ENSG_MT1"; transcript_id "ENST_MT1"; gene_type "protein_coding";
chrM\tENSEMBL\texon\t300\t400\t.\t+\t.\tgene_id "ENSG_MT2"; transcript_id "ENST_MT2"; gene_type "protein_coding";
1\tensembl\texon\t100\t250\t.\t+\t.\tgene_id "ENSMUSG1"; transcript_id "ENSMUST1";
1\tensembl\tgene\t100\t500\t.\t+\t.\tgene_id "ENSMUSG1"; gene_biotype "lincRNA";
1\tensembl\texon\t2000\t2400\t.\t-\t.\tgene_id "ENSMUSG2"; transcript_id "ENSMUST2"; gene_biotype "antisense"; transcript_biotype "antisense";
MT\tensembl\texon\t50\t150\t.\t+\t.\tgene_id "ENSMUSG_MT1"; transcript_id "ENSMUST_MT1"; gene_biotype "protein_coding";
MT\tensembl\texon\t250\t350\t.\t+\t.\tgene_id "ENSMUSG_MT2"; transcript_id "ENSMUST_MT2"; gene_biotype "protein_coding";
"""
    with gzip.open(gtf, "wt") as handle:
        handle.write(content)
    regions = extract_regions(gtf)
    assert regions == [
        ("1", "+", 100, 250),
        ("1", "-", 2000, 2400),
        ("MT", "+", 50, 150),
        ("MT", "+", 250, 350),
        ("chr1", "+", 2000, 2500),
        ("chr1", "-", 3500, 3900),
        ("chrM", "+", 100, 200),
        ("chrM", "+", 300, 400),
    ]


def test_chrom_mismatch_raises_helpful_error(tmp_path):
    gtf = tmp_path / "gencode.gtf"
    gtf.write_text('chr1\tHAVANA\texon\t100\t300\t.\t+\t.\tgene_type "protein_coding"; transcript_id "t1";\n')
    with pytest.raises(ValueError, match="zero overlap"):
        extract_regions(gtf, allowed_chroms={"1", "2"})


def test_one_step_run_with_gtf_filters_to_bam_chroms(tmp_path, monkeypatch):
    gtf = tmp_path / "annot.gtf"
    gtf.write_text(
        'chr1\tHAVANA\texon\t100\t400\t.\t+\t.\tgene_type "lncRNA"; transcript_id "t1";\n'
        'chrUn\tHAVANA\texon\t100\t400\t.\t+\t.\tgene_type "protein_coding"; transcript_id "t2";\n'
    )
    bam = tmp_path / "sample.bam"
    header = {"SQ": [{"SN": "chr1", "LN": 5000}]}
    with pysam.AlignmentFile(bam, "wb", header=header):
        pass

    seen = {}

    def fake_run(inputs, out, options, cores, seed):
        seen["regions_text"] = inputs.regions.read_text()
        out.mkdir(parents=True, exist_ok=False)
        return dict(summary={"regions": 1}, wall_seconds=0.1)

    monkeypatch.setattr(cli, "run", fake_run)
    outdir = tmp_path / "run_out"
    rc = cli.main(["run", "--gtf", str(gtf), "--bam", str(bam), "--out", str(outdir)])
    assert rc == 0
    assert seen["regions_text"] == "chr1\t100\t400\t+\n"
    assert (outdir / "prepared_regions.tsv").read_text() == "chr1\t100\t400\t+\n"
