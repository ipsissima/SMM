"""Offline safety and retry tests for the unpublished-draft uploader."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import zenodo_deposit as z

class Tests(unittest.TestCase):
    def draft(self, ident=17, *, submitted=False, marker=True):
        m=z.metadata()
        if not marker: m["notes"]="Other project"
        return dict(id=ident,metadata=m,submitted=submitted,
                    links={"bucket":z.BASE+"/api/files/test"})
    def client(self):
        c=z.Client("not-a-real-token")
        c.get=MagicMock()
        c.request=MagicMock()
        return c
    def test_metadata(self):
        m=z.metadata()
        self.assertEqual(m["upload_type"],"dataset")
        self.assertEqual(m["access_right"],"restricted")
        self.assertNotIn("license",m)
        self.assertIn(z.MARKER,m["notes"])
        self.assertTrue(m["prereserve_doi"])
    def test_create_once(self):
        c=self.client()
        c.get.return_value=[]
        c.request.return_value.json.return_value=self.draft()
        self.assertEqual(c.find_or_create()["id"],17)
        self.assertEqual(c.request.call_count,1)
        self.assertEqual(c.request.call_args.args,("POST",z.DEPOSITS))
    def test_resume_without_creating(self):
        c=self.client()
        c.get.side_effect=[[self.draft()],self.draft()]
        self.assertEqual(c.find_or_create()["id"],17)
        c.request.assert_not_called()
    def test_refuse_duplicate(self):
        c=self.client()
        c.get.return_value=[self.draft(),self.draft(18)]
        with self.assertRaises(z.DepositError): c.find_or_create()
        c.request.assert_not_called()
    def test_refuse_published(self):
        c=self.client()
        c.get.return_value=[self.draft(submitted=True)]
        with self.assertRaises(z.DepositError): c.find_or_create()
        c.request.assert_not_called()
    def test_refuse_unrelated_id(self):
        c=self.client()
        c.get.return_value=self.draft(marker=False)
        with self.assertRaises(z.DepositError): c.find_or_create("17")
        c.request.assert_not_called()
    def test_remote_integrity(self):
        expected=[dict(name="a.zip",size=5,sha256="unused",md5="0123")]
        got=z.index_remote([dict(filename="a.zip",filesize=5,checksum="md5:0123")])
        z.verify_remote(got,expected,complete=True)
        z.verify_remote({},expected,complete=False)
        for remote,complete in [
            ({},True),({"extra":dict(size=5,md5="0123")},False),
            ({"a.zip":dict(size=6,md5="0123")},False),
            ({"a.zip":dict(size=5,md5="9999")},False),
        ]:
            with self.assertRaises(z.DepositError):
                z.verify_remote(remote,expected,complete=complete)
    def test_url_boundary(self):
        self.assertEqual(z.trusted_url(z.BASE+"/api/files/a"),z.BASE+"/api/files/a")
        for url in ["http://zenodo.org/api/files/a",
                    "https://zenodo.org.evil.example/api/files/a",
                    "https://zenodo.org@evil.example/path",
                    "https://sandbox.zenodo.org/api/files/a"]:
            with self.assertRaises(z.DepositError): z.trusted_url(url)
    def test_hashes(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"a.txt";p.write_bytes(b"abc")
            h=z.hashes(p)
            self.assertEqual(h["size"],3)
            self.assertEqual(h["sha256"],"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            self.assertEqual(h["md5"],"900150983cd24fb0d6963f7d28e17f72")
    def test_frozen_inventory(self):
        m=z.bulk_manifest()
        self.assertEqual(m["asset_count"],38)
        self.assertEqual(m["total_bytes"],1463801977)
    def test_no_publication_endpoint(self):
        self.assertNotIn("/actions/publish",(ROOT/"scripts/zenodo_deposit.py").read_text())
if __name__=="__main__":
    unittest.main()
