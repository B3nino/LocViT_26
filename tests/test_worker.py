import tempfile, unittest
from pathlib import Path
from lvt.worker import load_model

class WorkerInputTests(unittest.TestCase):
    def test_yaml_cannot_be_converted_as_weights(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.yaml";p.write_text("names: [object]")
            with self.assertRaisesRegex(Exception,"trained .pt"):load_model(p)

if __name__=="__main__":unittest.main()

