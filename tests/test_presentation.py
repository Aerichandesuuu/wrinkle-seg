"""Synthetic display contracts;no model/data/reference assets required."""
import hashlib,math,tempfile,unittest
from pathlib import Path
from PIL import Image,ImageDraw
from ui.presentation import MISSING_VALUE,format_area,format_density,format_number,percentile_progress,preview_image

class PresentationTests(unittest.TestCase):
    def test_density_examples_zero_and_invalid(self):
        self.assertEqual(format_density(0.101015),'10,10%')
        self.assertEqual(format_density(0),'0,00%')
        self.assertEqual(format_density(1),'100,00%')
        for value in [None,'0.1',True,float('nan'),float('inf'),-0.1,1.01]:
            self.assertEqual(format_density(value),MISSING_VALUE)

    def test_vietnamese_numeric_separators(self):
        self.assertEqual(format_number(5317.66),'5.317,66')
        self.assertEqual(format_number(0),'0,00')
        self.assertEqual(format_number(-0.0),'0,00')
        self.assertEqual(format_number(18.5,1),'18,5')
        self.assertEqual(format_number(18470,0),'18.470')
        for value in [None,True,'5317.66',math.nan,math.inf,-1]:self.assertEqual(format_number(value),MISSING_VALUE)

    def test_area_is_integer_pixel_count(self):
        self.assertEqual(format_area(18470),'18.470')
        self.assertEqual(format_area(0),'0')
        self.assertEqual(format_area(18470.0),'18.470')
        self.assertEqual(format_area(12345678901234567890),'12.345.678.901.234.567.890')
        for value in [None,False,1.5,-1,math.inf]:self.assertEqual(format_area(value),MISSING_VALUE)

    def test_display_precision_validation(self):
        for decimals in [-1,7,True,1.5]:
            with self.assertRaises(ValueError):format_number(1,decimals)

    def test_percentile_progress_zero_and_invalid(self):
        self.assertEqual(percentile_progress(0),0)
        self.assertEqual(percentile_progress(50),0.5)
        self.assertEqual(percentile_progress(100),1)
        for value in [None,True,math.nan,math.inf,-1,101]:self.assertIsNone(percentile_progress(value))

    def test_thumbnail_aspect_bound_and_no_upscale(self):
        for size in [(800,1600),(1600,800),(1300,777),(40,20)]:
            original=Image.new('RGB',size,(17,31,47));before=original.tobytes()
            preview=preview_image(original)
            self.assertLessEqual(max(preview.size),400)
            self.assertGreater(min(preview.size),0)
            self.assertLessEqual(abs(preview.width*size[1]-preview.height*size[0]),max(size))
            self.assertEqual(original.size,size);self.assertEqual(original.tobytes(),before)
            if max(size)<400:self.assertEqual(preview.size,size)

    def test_categorical_preview_does_not_rewrite_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic_binary.png'
            source=Image.new('L',(512,1024),0);ImageDraw.Draw(source).rectangle((0,0,255,1023),fill=255);source.save(path)
            before=path.read_bytes();digest=hashlib.sha256(before).hexdigest()
            preview=preview_image(path,label_map=True)
            self.assertTrue(set(preview.getdata())<={0,255})
            self.assertEqual(preview.size,(200,400))
            self.assertEqual(path.read_bytes(),before);self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)

    def test_invalid_preview_bound(self):
        for bound in [0,-1,True,2.5]:
            with self.assertRaises(ValueError):preview_image(Image.new('RGB',(8,8)),max_edge=bound)

if __name__=='__main__':unittest.main()
