"""Asset-free presentation tests. Synthetic UI values are never production fallbacks."""
import copy
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import app
from ui.service import friendly_error, inspect_upload

class RecordingUI:
    """Record rendering only; never initialize Streamlit/server/models."""
    def __init__(self):
        self.calls=[]
        self.column_config=types.SimpleNamespace(NumberColumn=lambda *a,**k:None)
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def columns(self,count):return [self]*count
    def expander(self,label,**kwargs):self.calls.append(('expander',label));return self
    def __getattr__(self,name):
        def record(*args,**kwargs):self.calls.append((name,*args,kwargs))
        return record

def synthetic_payload():
    """Only a renderer contract fixture; does not imitate a scientific prediction."""
    whole={'density':0.123456789012345,'skeleton_length':123.456789,'area':321,'component_count':7}
    roi={key:dict(whole) for key in app.REGION_NAMES}
    return {'whole_face':whole,'roi':roi,'segmentation':{'device':'cuda:0'},'warnings':[],
            'wbal':{'grade':2,'label_vi':'Trung bình','density_percentile':51.23456789,
                    'skeleton_length_percentile':65.4321987,'burden_percentile':58.333383295,
                    'top_roi_regions':[{'roi':key,'density':0.123456789012345} for key in roi],
                    'scientific_boundary':'synthetic renderer-only note'}}

class VietnameseGuiTests(unittest.TestCase):
    def test_vietnamese_title_flow_and_default_mode(self):
        source=Path(app.__file__).read_text(encoding='utf-8')
        for label in ['Phân tích nếp nhăn khuôn mặt','Ứng dụng phân đoạn ảnh bằng học sâu.',
                      'Bước 1 — Chọn ảnh','Bước 2 — Phân tích','Bước 3 — Xem kết quả','Tải ảnh khuôn mặt','Phân tích ảnh']:
            self.assertIn(label,source)
        self.assertIn('["Ảnh khuôn mặt thông thường", "Ảnh đã chuẩn hóa',source)
        self.assertNotIn('st.sidebar',source)
        self.assertNotIn('st.exception',source)
        self.assertNotIn('Technical details',source)

    def test_render_is_read_only_and_keeps_download_bytes(self):
        payload=synthetic_payload();before=copy.deepcopy(payload);ui=RecordingUI()
        filenames=['input_image.png','standardized_input.png','parser_support.png','predicted_mask.png','overlay.png','roi_map.png','roi_overlay.png']
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in filenames:Image.new('RGB',(16,24),(17,31,47)).save(root/name,format='PNG')
            raw=json.dumps(payload,ensure_ascii=False).encode('utf-8');(root/'result.json').write_bytes(raw)
            with patch.object(app,'st',ui),patch.object(app,'result_file',side_effect=lambda result,name:root/name) as resolver:
                app.render_result(payload)
        self.assertEqual(payload,before)
        image_names={call.args[1] for call in resolver.call_args_list if call.args[1].endswith('.png')}
        self.assertEqual(image_names,set(filenames))
        downloads=[c for c in ui.calls if c[0]=='download_button']
        self.assertEqual([c[-1]['file_name'] for c in downloads],['predicted_mask.png','overlay.png','result.json'])
        self.assertEqual(downloads[-1][2],raw)
        self.assertEqual(json.loads(downloads[-1][2])['whole_face']['density'],before['whole_face']['density'])
        metrics={c[1]:c[2] for c in ui.calls if c[0]=='metric'}
        self.assertEqual(metrics['Tỷ lệ diện tích nếp nhăn'],'12,35%')
        self.assertEqual(metrics['Tổng chiều dài đường nếp nhăn'],'123,46 px')
        self.assertIn('Mức độ nếp nhăn tương đối: Mức 2/3',[c[1] for c in ui.calls if c[0]=='subheader'])
        self.assertIn(app.SCIENTIFIC_NOTE,[c[1] for c in ui.calls if c[0]=='caption'])

    def test_errors_are_vietnamese_and_do_not_echo_paths(self):
        errors=[
          ('Required external assets missing: segmentation checkpoint C:/private_fixture/best_model.pth','Chưa tìm thấy tệp mô hình cần thiết'),
          ('missing parser source C:/private_fixture/model.py','Bộ tách vùng khuôn mặt'),
          ('missing parser checkpoint C:/private_fixture/79999_iter.pth','Bộ tách vùng khuôn mặt'),
          ('missing frozen WBAL reference C:/private_fixture/reference.csv','bảng tham chiếu WBAL'),
          ('Frozen parser source SHA256 mismatch C:/private_fixture/model.py','Phân tích đã dừng'),
          ('CUDA out of memory C:/private_fixture/log','thiết bị xử lý'),
          ('checkpoint state_dict initialization failed C:/private_fixture/model','Không khởi tạo được mô hình'),
          ('Python config unavailable C:/private_fixture/config','Môi trường xử lý'),
          ('unreadable image C:/private_fixture/photo','Chưa đọc được ảnh'),
          ('unclassified failure C:/private_fixture/anything','Phân tích chưa hoàn tất'),
        ]
        for message,expected in errors:
            with self.subTest(expected=expected):
                visible=friendly_error(RuntimeError(message))
                self.assertIn(expected,visible);self.assertNotIn('private_fixture',visible)
                self.assertNotIn('Traceback',visible)

    def test_upload_limits_and_modes_are_preserved(self):
        image=io.BytesIO();Image.new('RGB',(16,16),(17,31,47)).save(image,format='PNG')
        self.assertEqual(inspect_upload(image.getvalue(),'external')[1]['width'],16)
        with self.assertRaisesRegex(ValueError,'1024'):inspect_upload(image.getvalue(),'standardized')
        with self.assertRaisesRegex(ValueError,'trống'):inspect_upload(b'','external')
        with self.assertRaisesRegex(ValueError,'20 MB'):inspect_upload(b'x'*(20*1024*1024+1),'external')
        with self.assertRaisesRegex(ValueError,'Không đọc được'):inspect_upload(b'not an image','external')
        gif=io.BytesIO();Image.new('RGB',(16,16)).save(gif,format='GIF')
        with self.assertRaisesRegex(ValueError,'Định dạng'):inspect_upload(gif.getvalue(),'external')

if __name__=='__main__':unittest.main()
