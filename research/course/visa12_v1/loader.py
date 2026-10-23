"""Explicit, read-only VisA archive adapter; no legacy global-path mutation."""
from pathlib import PurePosixPath
import hashlib
import io
import tarfile
from PIL import Image


class ArchiveLoader:
    def __init__(self, archive):
        self.tar = tarfile.open(archive, 'r:')
        self.members = {}
        for member in self.tar:
            name = member.name.removeprefix('./')
            if not member.isfile():
                continue
            if name in self.members:
                self.close()
                raise ValueError(f'Duplicate archive member: {name}')
            self.members[name] = member

    def close(self):
        self.tar.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _bytes(self, name, expected_sha256=None):
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Unsafe relative data path')
        payload = self.tar.extractfile(self.members[name]).read()
        if expected_sha256 and hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError(f'Content hash mismatch: {name}')
        return payload

    def load(self, sample):
        """Return native RGB image and native binary L mask (0/255).

        Normal masks are explicitly synthesized from the official normal label;
        a missing anomaly mask fails rather than becoming a normal target.
        This adapter performs no model normalization or anomaly scoring.
        """
        with Image.open(io.BytesIO(self._bytes(sample['image'], sample.get('image_sha256') or (sample.get('image_audit') or {}).get('sha256')))) as src:
            image = src.convert('RGB')
        if sample['label'] == 0:
            if sample.get('mask'):
                raise ValueError('Normal sample unexpectedly has a mask')
            mask = Image.new('L', image.size, 0)
        elif sample['label'] == 1 and sample.get('mask'):
            with Image.open(io.BytesIO(self._bytes(sample['mask'], sample.get('mask_sha256') or (sample.get('mask_audit') or {}).get('sha256')))) as src:
                mask = src.convert('L').point(lambda x: 255 if x > 0 else 0)
            if mask.size != image.size or mask.getbbox() is None:
                raise ValueError('Invalid anomalous mask geometry/content')
        else:
            raise ValueError('Unknown label or missing anomaly mask')
        return image, mask


def geometry(image, track):
    """CPU geometry smoke only; normalization remains model-specific."""
    if track == 'common448':
        return image.resize((448, 448), Image.Resampling.BILINEAR)
    if track == 'native_ac518':
        return image.resize((518, 518), Image.Resampling.BICUBIC)
    if track == 'native_ad448':
        w, h = image.size
        size = (448, int(448 * h / w)) if w <= h else (int(448 * w / h), 448)
        result = image.resize(size, Image.Resampling.BICUBIC)
        return result.crop((0, 0, size[0] // 14 * 14, size[1] // 14 * 14))
    raise ValueError(f'Unknown track: {track}')
