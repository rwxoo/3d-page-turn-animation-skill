"""Fixed-coordinate RGBA comparison. Requires Pillow; never aligns images."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageChops, ImageFilter


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count_on(mask):
    return sum(mask.histogram()[1:])


def compare_images(reference, rendered, alpha_threshold=127):
    if reference.size != rendered.size:
        raise ValueError('Images must have identical dimensions; no automatic fitting is allowed')
    if not 0 <= alpha_threshold < 255:
        raise ValueError('alpha_threshold must be in [0, 254]')
    a, b = reference.convert('RGBA'), rendered.convert('RGBA')
    difference = ImageChops.difference(a, b)
    pixels = a.width * a.height
    pixel_data = difference.get_flattened_data() if hasattr(difference, 'get_flattened_data') else difference.getdata()
    raw = {'exactlyEqualPixels': sum(not any(d) for d in pixel_data),
           'totalPixels': pixels,
           'meanAbsoluteChannelError': sum(i*n for band in difference.split() for i, n in enumerate(band.histogram()))/(4*pixels),
           'maximumChannelError': max(hi for lo, hi in difference.getextrema())}
    raw['exactPixelFraction'] = raw['exactlyEqualPixels']/pixels
    mask_a = a.getchannel('A').point(lambda x: 255 if x > alpha_threshold else 0)
    mask_b = b.getchannel('A').point(lambda x: 255 if x > alpha_threshold else 0)
    intersection = count_on(ImageChops.darker(mask_a, mask_b))
    union = count_on(ImageChops.lighter(mask_a, mask_b))
    contours = {}
    for radius in (0, 1, 2, 3):
        dilate_a = mask_a.filter(ImageFilter.MaxFilter(2*radius+1)) if radius else mask_a
        dilate_b = mask_b.filter(ImageFilter.MaxFilter(2*radius+1)) if radius else mask_b
        contours[str(radius)] = {
            'excessPixels': count_on(ImageChops.subtract(mask_b, dilate_a)),
            'missingPixels': count_on(ImageChops.subtract(mask_a, dilate_b))}
    composite = {}
    for name, color in [('black', (0, 0, 0, 255)), ('white', (255, 255, 255, 255))]:
        ac = Image.alpha_composite(Image.new('RGBA', a.size, color), a).convert('RGB')
        bc = Image.alpha_composite(Image.new('RGBA', a.size, color), b).convert('RGB')
        ds = ImageChops.difference(ac, bc)
        composite[name] = {'meanAbsoluteChannelError': sum(i*n for band in ds.split() for i, n in enumerate(band.histogram()))/(3*pixels),
                           'maximumChannelError': max(hi for lo, hi in ds.getextrema())}
    return {'size': list(a.size), 'rgba': raw, 'composited': composite,
            'alphaThreshold': alpha_threshold, 'silhouetteIoU': intersection/union if union else 1.0,
            'contourTolerancePixels': contours,
            'distanceMetric': 'Chebyshev pixel distance (square dilation), not Euclidean distance',
            'scope': 'Fixed 2D frame comparison only; no mechanical or visual acceptance decision'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('rendered', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--roi', nargs=4, type=int, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    parser.add_argument('--alpha-threshold', type=int, default=127)
    args = parser.parse_args()
    with Image.open(args.reference) as source_a, Image.open(args.rendered) as source_b:
        a, b = source_a.convert('RGBA'), source_b.convert('RGBA')
    original_size = a.size
    if a.size != b.size:
        parser.error('Reference and render dimensions differ; resize at export using the same known transform')
    if args.roi:
        x, y, w, h = args.roi
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > a.width or y+h > a.height:
            parser.error('ROI must lie inside both images')
        a, b = a.crop((x, y, x+w, y+h)), b.crop((x, y, x+w, y+h))
    result = compare_images(a, b, args.alpha_threshold)
    # File names rather than absolute workstation paths keep reports portable.
    result.update(reference={'file': args.reference.name, 'sha256': sha256(args.reference)},
                  rendered={'file': args.rendered.name, 'sha256': sha256(args.rendered)},
                  originalSize=list(original_size), roi=args.roi,
                  differenceImage='Absolute RGBA difference, no visual amplification')
    args.out.mkdir(parents=True, exist_ok=True)
    Image.blend(a, b, .5).save(args.out/'overlay-50.png')
    diff = ImageChops.difference(a, b)
    # Display RGB deltas as opaque pixels: a zero alpha delta must not hide them.
    diff.convert('RGB').save(args.out/'rgb-difference.png')
    diff.getchannel('A').save(args.out/'alpha-difference.png')
    (args.out/'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
