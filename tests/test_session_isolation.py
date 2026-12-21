import os
import tempfile
import unittest
from datetime import date

from database import add_log, delete_log, get_all_logs, seed_demo_data


class SessionIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_logs_are_only_visible_to_their_session(self) -> None:
        add_log(
            date(2026, 1, 1),
            "Transport",
            "Metro / Local Train",
            10,
            db_path=self.db_path,
            session_id="session-a",
        )
        add_log(
            date(2026, 1, 2),
            "Transport",
            "Metro / Local Train",
            20,
            db_path=self.db_path,
            session_id="session-b",
        )

        self.assertEqual(len(get_all_logs(self.db_path, "session-a")), 1)
        self.assertEqual(len(get_all_logs(self.db_path, "session-b")), 1)
        self.assertTrue(get_all_logs(self.db_path, "session-c").empty)

    def test_delete_is_scoped_to_the_session(self) -> None:
        log_id = add_log(
            date(2026, 1, 1),
            "Transport",
            "Metro / Local Train",
            10,
            db_path=self.db_path,
            session_id="session-a",
        )

        delete_log(log_id, db_path=self.db_path, session_id="session-b")

        self.assertEqual(len(get_all_logs(self.db_path, "session-a")), 1)

    def test_reset_demo_data_only_resets_owning_session(self) -> None:
        seed_demo_data(db_path=self.db_path, end_date=date(2026, 1, 30), session_id="session-a")
        seed_demo_data(db_path=self.db_path, end_date=date(2026, 1, 30), session_id="session-b")
        session_b_before = get_all_logs(self.db_path, "session-b")

        inserted = seed_demo_data(
            force=True,
            db_path=self.db_path,
            end_date=date(2026, 2, 28),
            session_id="session-a",
        )

        self.assertGreater(inserted, 0)
        self.assertEqual(get_all_logs(self.db_path, "session-b").to_dict("records"), session_b_before.to_dict("records"))
        self.assertEqual(
            get_all_logs(self.db_path, "session-a")["log_date"].max(),
            date(2026, 2, 28),
        )


if __name__ == "__main__":
    unittest.main()
