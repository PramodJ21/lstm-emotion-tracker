import unittest

from app import create_app


class ApplicationTests(unittest.TestCase):
    def test_reading_protocol_and_replacement(self):
        calls = []

        def predict(group, state):
            calls.append((group, state))
            return [0, 1, 0, 0, 0, 0], group

        client = create_app(predict).test_client()
        self.assertEqual(client.get("/").status_code, 200)
        response = client.post("/api/readings", json={"text": "A short story.\n\nThe end."})
        self.assertEqual(response.status_code, 201)
        reading = response.get_json()
        self.assertEqual(reading["index"], -1)
        self.assertEqual(reading["mood"], "neutral")
        url = f"/api/readings/{reading['id']}"
        first = client.post(f"{url}/step", json={"expected": 0, "generation": 0})
        retry = client.post(f"{url}/step", json={"expected": 0, "generation": 0})
        self.assertEqual(first.get_json(), retry.get_json())
        self.assertEqual(len(calls), 1)
        final = client.post(f"{url}/step", json={"expected": 1, "generation": 0}).get_json()
        self.assertEqual((final["index"], final["mood"], final["finished"]), (1, "joy", True))
        replacement = client.post("/api/readings", json={"text": "Another story."}).get_json()
        self.assertEqual(replacement["index"], -1)
        self.assertEqual(replacement["mood"], "neutral")
        client.post(f"/api/readings/{replacement['id']}/step", json={"expected": 0, "generation": 0})
        self.assertEqual(calls[-1], ("Another story.", None))
        self.assertEqual(client.post(f"{url}/restart", json={"generation": 0}).get_json()["index"], -1)
        self.assertEqual(client.post(f"{url}/step", json={"expected": 0, "generation": 0}).status_code, 409)

    def test_invalid_story(self):
        client = create_app(lambda *_args: None).test_client()
        self.assertEqual(client.post("/api/readings", json={"text": "… "}).status_code, 400)
        self.assertEqual(client.post("/api/readings", json={"text": "x " * 600_000}).status_code, 413)
