import unittest
from unittest.mock import patch, sentinel


class NerDatasetLoaderTests(unittest.TestCase):
    def test_rebuilds_tokenized_dataset_when_saved_metadata_is_incompatible(self):
        from NER import dataset_loader

        incompatible_error = ValueError(
            "Feature type 'List' not found. Available feature types: ['Value', 'Sequence']"
        )

        with patch.object(dataset_loader, "load_from_disk", side_effect=[incompatible_error, sentinel.dataset]) as mock_load:
            with patch.object(dataset_loader, "build_and_save_dataset") as mock_build:
                result = dataset_loader.load_or_rebuild_tokenized_dataset()

        self.assertIs(result, sentinel.dataset)
        self.assertEqual(mock_load.call_count, 2)
        mock_build.assert_called_once_with()

    def test_rebuilds_tokenized_dataset_when_missing_on_disk(self):
        from NER import dataset_loader

        with patch.object(dataset_loader, "load_from_disk", side_effect=[FileNotFoundError("missing"), sentinel.dataset]) as mock_load:
            with patch.object(dataset_loader, "build_and_save_dataset") as mock_build:
                result = dataset_loader.load_or_rebuild_tokenized_dataset()

        self.assertIs(result, sentinel.dataset)
        self.assertEqual(mock_load.call_count, 2)
        mock_build.assert_called_once_with()

    def test_reraises_unrelated_value_errors(self):
        from NER import dataset_loader

        unrelated_error = ValueError("some other parsing issue")

        with patch.object(dataset_loader, "load_from_disk", side_effect=unrelated_error):
            with patch.object(dataset_loader, "build_and_save_dataset") as mock_build:
                with self.assertRaisesRegex(ValueError, "some other parsing issue"):
                    dataset_loader.load_or_rebuild_tokenized_dataset()

        mock_build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
