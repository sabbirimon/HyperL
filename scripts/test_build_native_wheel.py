# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_native_wheel import publish_wheel


class WheelPublication(unittest.TestCase):
    def test_preserves_another_build_and_its_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            staged, output = root / 'staged', root / 'sdk.whl'
            other = root / '.sdk.whl.tmp'
            other.write_bytes(b'other builder')
            staged.write_bytes(b'first')
            publish_wheel(staged, output)
            staged.write_bytes(b'second')
            with self.assertRaises(FileExistsError):
                publish_wheel(staged, output)
            self.assertEqual(output.read_bytes(), b'first')
            self.assertEqual(other.read_bytes(), b'other builder')
            self.assertEqual(set(root.iterdir()), {staged, output, other})

    def test_interruption_cleans_only_owned_staging_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            staged = root / 'input'
            staged.write_bytes(b'candidate')
            with patch('build_native_wheel.os.link', side_effect=OSError('interrupted')):
                with self.assertRaisesRegex(OSError, 'interrupted'):
                    publish_wheel(staged, root / 'sdk.whl')
            self.assertEqual(list(root.iterdir()), [staged])


if __name__ == '__main__':
    unittest.main()
