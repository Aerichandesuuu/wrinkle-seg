"""Asset-free tests: synthetic bytes/images and source contracts only."""
import ast
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from src.config import assets
from src.config.paths import PROJECT_ROOT, RUNTIME_ROOT
from ui.service import inspect_upload, result_file

class ReleaseStaticTests(unittest.TestCase):
    def test_missing_checksum_asset(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(assets.AssetValidationError):
                assets.require_sha256(Path(folder)/"absent", "0"*64, "synthetic")

    def test_checksum_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"fixture.txt";path.write_bytes(b"synthetic")
            assets.require_sha256(path, hashlib.sha256(b"synthetic").hexdigest(), "synthetic")
            path.write_bytes(b"changed")
            with self.assertRaises(assets.AssetValidationError):
                assets.require_sha256(path, hashlib.sha256(b"synthetic").hexdigest(), "synthetic")

    def synthetic_parser_files(self, folder):
        files = {name: ("# synthetic unit fixture " + name + "\n").encode()
                 for name in assets.PARSER_SOURCE_SHA256}
        for name, data in files.items(): (Path(folder)/name).write_bytes(data)
        return {name:hashlib.sha256(data).hexdigest() for name,data in files.items()}

    def test_parser_pin_without_git(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            pins=self.synthetic_parser_files(folder)
            with patch.dict(assets.PARSER_SOURCE_SHA256,pins,clear=True):
                evidence=assets.verify_parser_source(Path(folder))
            self.assertFalse(evidence["nested_git_required"])
            self.assertFalse((Path(folder)/".git").exists())

    def test_tampered_parser_copy_fails(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            pins=self.synthetic_parser_files(folder)
            (Path(folder)/"model.py").write_bytes(b"tampered")
            with patch.dict(assets.PARSER_SOURCE_SHA256,pins,clear=True):
                with self.assertRaises(assets.AssetValidationError): assets.verify_parser_source(Path(folder))

    def test_bridge_rejects_invalid_weights_before_model(self):
        from unittest.mock import patch
        from src.preprocessing.face_parser_bridge import FaceParserBridge
        with tempfile.TemporaryDirectory() as folder:
            pins=self.synthetic_parser_files(folder)
            checkpoint=Path(folder)/"synthetic.bin";checkpoint.write_bytes(b"not a checkpoint")
            with patch.dict(assets.PARSER_SOURCE_SHA256,pins,clear=True):
                with self.assertRaises(assets.AssetValidationError):
                    FaceParserBridge(Path(folder),checkpoint,object())

    def test_arbitrary_reference_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"reference.csv"
            path.write_text("pred_density,pred_skeleton_length\n0.1,2\n")
            with self.assertRaises(assets.AssetValidationError): assets.verify_wbal_reference(path)

    def test_synthetic_upload_decode(self):
        stream=io.BytesIO();Image.new("RGB",(16,16),(17,31,47)).save(stream,format="PNG")
        image,info=inspect_upload(stream.getvalue(),"external")
        self.assertEqual(image.size,(16,16));self.assertEqual(info["format"],"PNG")
        with self.assertRaises(ValueError): inspect_upload(stream.getvalue(),"standardized")

    def test_upload_rejects_non_image(self):
        with self.assertRaises(ValueError): inspect_upload(b"synthetic non-image")

    def test_artifact_path_traversal_refused(self):
        with self.assertRaises(ValueError): result_file({"artifacts":{"output_directory":"../outside"}},"result.json")
        with self.assertRaises(ValueError): result_file({"artifacts":{"output_directory":"gui_runs/synthetic/result"}},"../outside")

    def test_runtime_relative_artifact_path(self):
        path=result_file({"artifacts":{"output_directory":"gui_runs/synthetic/result"}},"result.json")
        self.assertEqual(path,(RUNTIME_ROOT/"gui_runs/synthetic/result/result.json").resolve())

    def test_no_model_construction_during_import(self):
        # Scientific construction is confined to callables, never module scope.
        tree=ast.parse((PROJECT_ROOT/"src/inference/single_image.py").read_text())
        for node in tree.body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef,ast.Import,ast.ImportFrom)): continue
            for call in ast.walk(node):
                if isinstance(call,ast.Call):
                    self.assertNotIn(ast.unparse(call.func),{"build_unet","restore_model","FaceParserBridge"})

if __name__ == "__main__": unittest.main()
