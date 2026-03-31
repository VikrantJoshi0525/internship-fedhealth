import unittest

from realtime.alert_manager import AlertManager


class AlertManagerTests(unittest.TestCase):
    def test_patient_summary_moves_to_watch_and_critical(self):
        manager = AlertManager(alert_log_path="./logs/test_alerts.jsonl")

        ventricular = {
            "class_name": "V",
            "class_description": "Ventricular ectopic",
            "confidence": 0.95,
            "is_abnormal": True,
            "alert": True,
            "class_id": 2,
            "all_probabilities": {"V": 0.95},
        }

        manager.process_classification(ventricular, patient_id="p1")
        manager.process_classification(ventricular, patient_id="p1")
        summary = manager.get_patient_summary("p1")
        self.assertEqual(summary["status"], "watch")

        manager.process_classification(ventricular, patient_id="p1")
        summary = manager.get_patient_summary("p1")
        self.assertEqual(summary["status"], "critical")
        self.assertEqual(summary["dominant_abnormal_class"], "V")


if __name__ == "__main__":
    unittest.main()
