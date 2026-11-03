"""Safety and specimen-grouping regression tests for public metadata audits."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

MODULE = Path(__file__).resolve().parents[1] / "scripts/research/audit_m2ad_metadata.py"
SPEC = importlib.util.spec_from_file_location("audit_m2ad_metadata", MODULE)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def row(status="Good", specimen="000", view="000", light="01"):
    return {"img_path": f"Bird/{status}/{specimen}/A{view}_I{light}.png",
            "view": view, "illumination": light, "object_name": specimen,
            "object_anomaly": int(status == "NG"), "image_anomaly": 0,
            "cls_name": "Bird", "mask_path": "", "seg_path": "", "detectable": ""}


def metadata(train=None, test=None):
    return {"train": {"Bird": train or [row()]},
            "test": {"Bird": test or [row("NG")]}}


class MetadataAuditTests(unittest.TestCase):
    def test_good_and_ng_numeric_ids_are_distinct_logical_specimens(self):
        result = audit.audit_metadata(metadata())
        self.assertEqual(result["counts"]["logical_specimens"], 2)
        self.assertEqual(result["logical_train_test_disjointness"]["status"], "PASS")
        self.assertEqual(result["physical_train_test_disjointness"]["status"], "UNVERIFIED")
        self.assertEqual(result["physical_train_test_disjointness"]["cross_split_category_directory_id_collisions_ignoring_status"], 1)

    def test_named_anomalous_specimen_preserves_complete_directory_identity(self):
        result = audit.audit_metadata(metadata(test=[row("NG", "scratch_1_000")]))
        self.assertEqual(result["counts"]["logical_specimens"], 2)
        self.assertEqual(audit.logical_identity("Bird/NG/scratch_1_000/A000_I01.png"),
                         ("Bird", "NG", "scratch_1_000"))

    def test_same_logical_specimen_in_different_lights_cannot_cross_split(self):
        with self.assertRaisesRegex(ValueError, "overlaps train/test"):
            audit.audit_metadata(metadata(test=[row(light="02")]))

    def test_complete_stack_grouped_by_specimen_and_view(self):
        train = [row(view=v, light=l) for v in audit.VIEWS for l in audit.LIGHTS]
        test = [row("NG", view=v, light=l) for v in audit.VIEWS for l in audit.LIGHTS]
        result = audit.audit_metadata(metadata(train, test))
        stacks = result["capture_stacks"]
        self.assertEqual(result["counts"]["logical_specimens"], 2)
        self.assertEqual(stacks["complete_12_by_10_logical_specimens"], 2)
        self.assertEqual(stacks["complete_10_light_specimen_view_groups"], 24)
        test.pop()
        result = audit.audit_metadata(metadata(train, test))
        self.assertEqual(result["capture_stacks"]["incomplete_logical_specimens"], 1)

    def test_duplicate_capture_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate image"):
            audit.audit_metadata(metadata(train=[row(), row()]))

    def test_path_and_metadata_disagreement_rejected(self):
        data = metadata()
        data["train"]["Bird"][0]["illumination"] = "02"
        with self.assertRaisesRegex(ValueError, "path mismatch"):
            audit.audit_metadata(data)

    def test_image_labels_and_detectable_cannot_change_audit(self):
        data = metadata()
        before = audit.audit_metadata(data)
        data["test"]["Bird"][0]["detectable"] = {"arbitrary": [1, 2, 3]}
        data["test"]["Bird"][0]["image_anomaly"] = "unused"
        self.assertEqual(before, audit.audit_metadata(data))

    def test_unsafe_paths_rejected(self):
        for value in ("../x", "/x", "a/../x", "a//x", "a\\x", "https://x", "a/./x"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit.validate_relative_path(value)

    def test_bounded_read_checks_actual_body(self):
        self.assertEqual(audit.bounded_read(io.BytesIO(b"123"), 3), b"123")
        with self.assertRaises(ValueError):
            audit.bounded_read(io.BytesIO(b"1234"), 3)

    def test_archive_only_accepts_expected_json_and_bounded_expansion(self):
        def archive(name, data):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(name, data)
            return stream.getvalue()
        data, member = audit.unpack_metadata(archive(audit.MEMBER, json.dumps(metadata())))
        self.assertEqual(data, metadata())
        self.assertEqual(member["member"], audit.MEMBER)
        for name in ("../meta_unsupervised.json", "image.png", "masks.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.unpack_metadata(archive(name, b"{}"))
        old_limit = audit.EXPANDED_LIMIT
        try:
            audit.EXPANDED_LIMIT = 10
            with self.assertRaisesRegex(ValueError, "decompressed"):
                audit.unpack_metadata(archive(audit.MEMBER, b" " * 11))
        finally:
            audit.EXPANDED_LIMIT = old_limit

    def test_receipt_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "receipt.json"
            audit.write_receipt(target, {"first": True})
            before = target.read_bytes()
            with self.assertRaises(FileExistsError):
                audit.write_receipt(target, {"second": True})
            self.assertEqual(target.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
