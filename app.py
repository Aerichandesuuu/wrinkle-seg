from __future__ import annotations

import hashlib
import logging

import streamlit as st
from ui.service import analyze_upload, friendly_error, inspect_upload, result_file
from ui.presentation import format_area, format_density, format_number, percentile_progress, preview_image

REGION_NAMES = {
    "forehead": "Trán",
    "left_eye": "Quanh mắt bên trái ảnh",
    "right_eye": "Quanh mắt bên phải ảnh",
    "left_cheek": "Má / nếp mũi–má bên trái ảnh",
    "right_cheek": "Má / nếp mũi–má bên phải ảnh",
    "mouth": "Quanh miệng",
    "chin": "Cằm / phần dưới khuôn mặt",
}
SCIENTIFIC_NOTE = (
    "Chỉ số được xác định tương đối so với dữ liệu tham chiếu của đề tài, "
    "không dùng để xác định tuổi thật hoặc chẩn đoán y khoa."
)

def render_result(result: dict) -> None:
    """Explain the existing payload;display copies/strings never feed scoring."""
    def show_image(filename: str,caption: str) -> None:
        path=result_file(result,filename)
        preview=preview_image(path,label_map=filename in {"predicted_mask.png","parser_support.png","roi_map.png"})
        st.image(preview,caption=caption,width="content")

    st.subheader("Xem kết quả")
    st.markdown("**Kết quả phân đoạn**")
    left,right=st.columns(2)
    with left:show_image("input_image.png","Ảnh đầu vào")
    with right:show_image("predicted_mask.png","Vùng nếp nhăn phát hiện")
    st.caption("Ảnh xem thu nhỏ; các tệp tải xuống giữ nguyên độ phân giải gốc. Ảnh không có nhãn đối chiếu không cho biết độ chính xác phân đoạn.")

    wbal=result["wbal"]
    st.subheader(f"Mức độ nếp nhăn tương đối: Mức {wbal['grade']}/3")
    st.markdown(f"**{wbal['label_vi']}**")
    if wbal["grade"]==3:
        st.caption("“Cao” có nghĩa là cao trong bộ tham chiếu của đề tài, không phải mức độ bệnh lý.")
    st.caption(SCIENTIFIC_NOTE)
    with st.expander("Cách xác định mức tương đối",expanded=False):
        st.caption("Phân vị cho biết vị trí tương đối của chỉ số so với các mẫu trong bộ tham chiếu.")
        st.caption("Phân vị không phải xác suất, độ tin cậy của mô hình, độ chính xác hay mức độ lâm sàng.")
        density_rank,length_rank,burden_rank=st.columns(3)
        density_rank.metric("Phân vị tỷ lệ diện tích",format_number(wbal["density_percentile"]))
        length_rank.metric("Phân vị chiều dài đường",format_number(wbal["skeleton_length_percentile"]))
        burden_rank.metric("Phân vị tổng hợp",format_number(wbal["burden_percentile"]))
        position=percentile_progress(wbal["burden_percentile"])
        if position is not None:st.progress(position,text="Phân vị tổng hợp: "+format_number(wbal["burden_percentile"],1))
        st.caption("Mức 0: phân vị 0–<25 · Mức 1: 25–<50 · Mức 2: 50–<75 · Mức 3: 75–100.")
        st.caption("Ngưỡng phân vị đã cố định theo bộ tham chiếu; không phải ngưỡng lâm sàng hay tuổi sinh học.")

    whole=result["whole_face"]
    density,length=st.columns(2)
    density.metric("Tỷ lệ diện tích nếp nhăn",format_density(whole["density"]),
                   help="Ví dụ 10,10% nghĩa là khoảng 10,10% số điểm ảnh trong vùng khuôn mặt hợp lệ được mô hình đánh dấu là nếp nhăn.")
    density.caption("Phần diện tích nếp nhăn được dự đoán trong vùng khuôn mặt hợp lệ.")
    length.metric("Tổng chiều dài đường nếp nhăn",format_number(whole["skeleton_length"])+" px",
                  help="Tổng chiều dài ước tính từ đường xương của vùng nếp nhăn dự đoán, tính trên ảnh đã chuẩn hóa.")
    length.caption("Chiều dài ước tính của các đường nếp nhăn dự đoán trên ảnh đã chuẩn hóa.")
    st.caption("Đây là số đo từ dự đoán ảnh, không phải phép đo y khoa. Pixel không tương đương milimét hoặc chiều dài thực trên da.")
    st.caption("Chất lượng ảnh, ánh sáng, góc chụp và nén ảnh có thể ảnh hưởng kết quả.")

    with st.expander("Xem ảnh chồng kết quả và ảnh chuẩn hóa",expanded=False):
        left,right=st.columns(2)
        with left:show_image("overlay.png","Nếp nhăn hiển thị trên ảnh")
        with right:show_image("standardized_input.png","Ảnh khuôn mặt sau chuẩn hóa")
        show_image("parser_support.png","Vùng khuôn mặt dùng để phân tích")
    with st.expander("Phân tích chi tiết theo vùng khuôn mặt",expanded=False):
        left,right=st.columns(2)
        with left:show_image("roi_map.png","Bản đồ vùng phân tích")
        with right:show_image("roi_overlay.png","Vùng phân tích trên ảnh")
        st.caption("Trái và phải tính theo ảnh. Các vùng là dải hình học có hướng dẫn từ bản đồ khuôn mặt.")
        st.caption("Tỷ lệ (%) trong từng vùng dùng diện tích hợp lệ của chính vùng đó, khác với tỷ lệ toàn mặt; không cộng các tỷ lệ vùng để được toàn mặt.")
        st.dataframe([
            {"Vùng":label,"Diện tích (điểm ảnh)":format_area(result["roi"][key]["area"]),
             "Tỷ lệ trong vùng (%)":format_density(result["roi"][key]["density"]),
             "Chiều dài (px)":format_number(result["roi"][key]["skeleton_length"])}
            for key,label in REGION_NAMES.items()
        ],hide_index=True,width="stretch")
        st.markdown("**Các vùng có tỷ lệ nếp nhăn cao nhất**")
        ranked=[row for row in wbal["top_roi_regions"] if row["density"]>0][:3]
        if ranked:
            st.markdown("\n".join(f"{index}. {REGION_NAMES[row['roi']]} — tỷ lệ trong vùng {format_density(row['density'])}" for index,row in enumerate(ranked,1)))
        else:st.info("Chưa phát hiện nếp nhăn trong các vùng phân tích.")
    with st.expander("Số đo chi tiết",expanded=False):
        st.metric("Diện tích nếp nhăn (điểm ảnh)",format_area(whole["area"])+" điểm ảnh",
                  help="Số điểm ảnh thuộc mask nếp nhăn dự đoán; không phải diện tích vật lý.")
        st.caption("Dữ liệu gốc của toàn mặt và bảy vùng: thành phần, đường xương, điểm cuối, nhánh, độ dày và các đặc trưng khác. Tên trường/độ chính xác gốc được giữ nguyên, không diễn giải thành chỉ số lâm sàng.")
        st.json({"whole_face":whole,"roi":result["roi"]})
        st.caption(f"Thiết bị xử lý: {str(result['segmentation']['device']).upper()}")
    for warning in result.get("warnings",[]):
        if warning!=wbal.get("scientific_boundary"):
            logging.getLogger(__name__).warning("Core result warning: %s",warning)
            st.warning("Kết quả có lưu ý bổ sung. Nhờ người cài đặt kiểm tra nhật ký trước khi diễn giải.")
    st.markdown("**Tải kết quả**")
    for column,(filename,label,mime) in zip(st.columns(3),(
        ("predicted_mask.png","Tải vùng nếp nhăn (PNG)","image/png"),
        ("overlay.png","Tải ảnh chồng kết quả (PNG)","image/png"),
        ("result.json","Tải số liệu đầy đủ (JSON)","application/json"),
    )):
        column.download_button(label,result_file(result,filename).read_bytes(),file_name=filename,mime=mime,on_click="ignore")

def main() -> None:
    """Keep original upload/mode token invalidation and explicit one-call action."""
    st.set_page_config(page_title="Phân tích nếp nhăn khuôn mặt", layout="wide")
    st.title("Phân tích nếp nhăn khuôn mặt")
    st.markdown("Ứng dụng phân đoạn ảnh bằng học sâu.")
    st.subheader("Chọn ảnh")
    uploaded = st.file_uploader("Tải ảnh khuôn mặt", type=["jpg", "jpeg", "png"],
                                accept_multiple_files=False, max_upload_size=20,
                                help="Chọn một ảnh tĩnh JPG hoặc PNG, tối đa 20 MB.")
    st.caption("JPG hoặc PNG · Tối đa 20 MB · Nên chọn ảnh rõ, khuôn mặt chiếm phần lớn khung hình.")
    with st.expander("Tùy chọn ảnh"):
        label = st.selectbox("Loại ảnh đầu vào", ["Ảnh khuôn mặt thông thường", "Ảnh đã chuẩn hóa (RGB 1024 × 1024)"])
        mode = "external" if label == "Ảnh khuôn mặt thông thường" else "standardized"
        if mode == "standardized":
            st.caption("Chỉ dùng ảnh RGB 1024 × 1024 đã giữ vùng mặt và đặt nền đen. Chế độ này bỏ qua parser; vẫn cần mô hình U-Net và bảng tham chiếu WBAL.")
        else:
            st.caption("Ảnh thông thường được chuẩn hóa bằng bộ tách vùng khuôn mặt đã cố định.")
        st.caption("Cả hai chế độ cần tệp mô hình và bảng tham chiếu riêng. Tài liệu cài đặt: docs/assets.md.")
    if uploaded is None:
        st.session_state.pop("analysis", None)
        st.session_state.pop("input_token", None)
        st.subheader("Bước 2 — Phân tích")
        st.button("Phân tích ảnh", type="primary", disabled=True)
        st.caption("Chọn ảnh để bật nút phân tích.")
        return
    data = uploaded.getvalue()
    token = (hashlib.sha256(data).hexdigest(), mode)
    if st.session_state.get("input_token") != token:
        st.session_state.pop("analysis", None)
        st.session_state["input_token"] = token
    try:
        preview, metadata = inspect_upload(data, mode)
    except ValueError as error:
        st.error("Không thể phân tích ảnh")
        st.caption(friendly_error(error))
        st.subheader("Phân tích")
        st.button("Phân tích ảnh", type="primary", disabled=True)
        return
    preview_slot=st.empty()
    if "analysis" not in st.session_state:
        preview_slot.image(preview_image(preview,max_edge=320),caption="Ảnh đầu vào",width="content")
    st.caption(f"{metadata['width']} × {metadata['height']} pixel · {metadata['format']}")
    st.subheader("Phân tích")
    if st.button("Phân tích ảnh", type="primary"):
        st.session_state.pop("analysis", None)
        try:
            with st.spinner("Đang phân tích nếp nhăn…"):
                st.session_state["analysis"] = analyze_upload(data, mode)
        except Exception as error:
            logging.getLogger(__name__).exception("Single-image analysis failed")
            st.error("Không thể phân tích ảnh")
            st.caption(friendly_error(error))
            st.caption("Tài liệu dành cho người cài đặt: docs/assets.md.")
    if "analysis" in st.session_state:
        record = st.session_state["analysis"]
        preview_slot.empty()
        st.success("Đã phân tích xong trong "+format_number(record["analysis_seconds"])+" giây.")
        try:
            render_result(record["result"])
        except (OSError, KeyError, ValueError):
            logging.getLogger(__name__).exception("Result rendering failed")
            st.error("Chưa thể hiển thị đầy đủ kết quả. Hãy phân tích lại để tạo kết quả mới.")

if __name__ == "__main__":
    main()
