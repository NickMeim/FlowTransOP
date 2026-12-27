"""Offline checks from the repository root after pip install -e ."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from flowtransop import load_archs4_ensemble

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "learning"))
import evaluate_translation as study
import upload_archs4 as upload


class Release(unittest.TestCase):
    def test_predictions(self):
        args = dict(fold=3, latent_dim=4, encoder_activation="ELU", decoder_activation="ELU",
                    encoder_1_hiddens=[8], encoder_2_hiddens=[8], decoder_1_hiddens=[8],
                    decoder_2_hiddens=[8], dropout_encoder=.2, dropout_decoder=.2,
                    dropout_input_encoder=.5, dropout_input_decoder=.2, bn_encoder=.6, bn_decoder=.6)
        torch.manual_seed(42)
        eh, em, dh, dm, old = study.build_models(args, 7, 5, "cpu")
        for model in (eh, em, dh, dm, old):
            model.eval()
        ck = dict(args=args, encoder_human=eh.state_dict(), encoder_mouse=em.state_dict(),
                  decoder_human=dh.state_dict(), decoder_mouse=dm.state_dict(),
                  flow_h2m=old.state_dict(), flow_m2h=old.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(ck, root / "full_ensemble_3_normal.pt")
            torch.save(ck, root / "fold_3_normal.pt")
            with ZipFile(root / "calibrated.zip", "w") as archive:
                legs = [study.Flow(4, 2, dtype=torch.float).eval() for _ in range(2)]
                for i, leg in enumerate(legs):
                    stream = io.BytesIO()
                    torch.save(leg.state_dict(), stream)
                    archive.writestr(f"{6+i}.pt", stream.getvalue())
            for variant, flows in [({}, legs), ({"variant": "original"}, [old, old])]:
                ensemble = load_archs4_ensemble(model_dir=root, ensemble_ids="3", device="cpu", **variant)
                for direction, enc, flow, dec, width in [
                        ("h2m", eh, flows[0], dm, 7), ("m2h", em, flows[1], dh, 5)]:
                    x = torch.randn(3, width)
                    y = dec(study.flow_step_n(flow, enc(x)))[0].detach().numpy()
                    np.testing.assert_allclose(ensemble.translate(x, direction), y, atol=1e-6)
            ck["args"]["fold"] = 2
            torch.save(ck, root / "fold_3_normal.pt")
            with self.assertRaises(ValueError):
                load_archs4_ensemble(model_dir=root, ensemble_ids="3")
            with self.assertRaises(FileNotFoundError):
                load_archs4_ensemble(model_dir=root, ensemble_ids="1")

    def test_draft(self):
        class Session:
            files = []
            def get(self, url, **kwargs):
                return Response(self.files if url.endswith("/files") else dict(
                    id=123, submitted=False, links=dict(bucket=upload.API + "/files/abcd")))
            def put(self, url, data, **kwargs):
                self.files.append(dict(filename="test", filesize=3,
                                       checksum="md5:" + upload.hashlib.md5(data.read()).hexdigest()))
                return Response(None)

        class Response:
            status_code = 200
            def __init__(self, value):
                self.value = value
            def json(self):
                return self.value

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test"
            file.write_bytes(b"abc")
            items = {"test": (file, upload.fingerprint(file))}
            session = Session()
            upload.stage(session, "123", items)
            upload.stage(session, "123", items)
            self.assertEqual(len(session.files), 1)
            session.files[0]["checksum"] = "wrong"
            with self.assertRaises(ValueError):
                upload.stage(session, "123", items)


if __name__ == "__main__":
    unittest.main()
