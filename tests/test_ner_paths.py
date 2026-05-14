import unittest
from pathlib import Path


class NerPathsTests(unittest.TestCase):
    def test_entry_scripts_have_direct_execution_bootstrap(self):
        project_root = Path(__file__).resolve().parents[1]
        script_paths = [
            project_root / "NER" / "demo.py",
            project_root / "NER" / "inference.py",
            project_root / "NER" / "train_torch.py",
            project_root / "NER" / "train_transformers.py",
        ]

        for script_path in script_paths:
            with self.subTest(script=script_path.name):
                source = script_path.read_text(encoding="utf-8")
                self.assertIn("ensure_project_root_on_path()", source)

    def test_paths_module_exposes_project_root_based_locations(self):
        from NER import paths

        self.assertEqual(paths.PACKAGE_DIR.name, "NER")
        self.assertEqual(paths.PROJECT_ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(paths.TOKENIZED_DATASET_DIR, paths.PROJECT_ROOT / "data" / "processed" / "my_tokenized_ner_dataset")
        self.assertEqual(paths.MODELS_DIR, paths.PROJECT_ROOT / "models")
        self.assertEqual(paths.TORCH_MODEL_PATHS, (paths.MODELS_DIR / "torch-trained_model.pth",))

    def test_demo_uses_root_package_import(self):
        demo_source = (Path(__file__).resolve().parents[1] / "NER" / "demo.py").read_text(encoding="utf-8")

        self.assertIn("from NER.inference import recognize_named_entities", demo_source)


if __name__ == "__main__":
    unittest.main()
