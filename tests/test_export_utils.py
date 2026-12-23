import unittest
from datetime import date

import pandas as pd

from export_utils import filter_logs_by_date_range


class ExportUtilsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logs = pd.DataFrame(
            [
                {"log_date": date(2026, 1, 1), "activity": "Metro"},
                {"log_date": "2026-01-02", "activity": "Bus"},
                {"log_date": date(2026, 1, 3), "activity": "Train"},
            ]
        )

    def test_date_range_includes_both_boundaries(self) -> None:
        selected = filter_logs_by_date_range(
            self.logs,
            date(2026, 1, 1),
            date(2026, 1, 2),
        )

        self.assertEqual(selected["activity"].tolist(), ["Metro", "Bus"])
        self.assertEqual(len(self.logs), 3)

    def test_empty_range_result_preserves_columns(self) -> None:
        selected = filter_logs_by_date_range(
            self.logs,
            date(2026, 2, 1),
            date(2026, 2, 2),
        )

        self.assertTrue(selected.empty)
        self.assertEqual(selected.columns.tolist(), self.logs.columns.tolist())

    def test_reversed_date_range_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Start date"):
            filter_logs_by_date_range(
                self.logs,
                date(2026, 1, 3),
                date(2026, 1, 1),
            )


if __name__ == "__main__":
    unittest.main()
