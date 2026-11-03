from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

class PPTXCompiler:
    @staticmethod
    def compile(img_dims, bg_path, text_elements, visual_assets, output_pptx):
        img_w, img_h = img_dims
        prs = Presentation()

        # Set slide dimensions matching the aspect ratio of the input image
        base_w = 8.0
        base_h = (img_h / img_w) * base_w
        prs.slide_width = Inches(base_w)
        prs.slide_height = Inches(base_h)

        slide = prs.slides.add_slide(prs.slide_layouts[6])

        # Layer 0: Background Canvas
        slide.shapes.add_picture(bg_path, Inches(0), Inches(0), width=prs.slide_width, height=prs.slide_height)

        # Layer 1: Floating Graphic Assets (Idol + Transparent Logos)
        for asset in visual_assets:
            a_left = Inches((asset["x"] / img_w) * base_w)
            a_top = Inches((asset["y"] / img_h) * base_h)
            a_w = Inches((asset["width"] / img_w) * base_w)
            a_h = Inches((asset["height"] / img_h) * base_h)
            slide.shapes.add_picture(asset["path"], a_left, a_top, width=a_w, height=a_h)

        # Layer 2: Editable In-Place Text Boxes
        for el in text_elements:
            left = Inches((el["x"] / img_w) * base_w)
            top = Inches((el["y"] / img_h) * base_h)
            width = Inches((el["width"] / img_w) * base_w * 1.08)
            height = Inches((el["height"] / img_h) * base_h * 1.15)

            tx_box = slide.shapes.add_textbox(left, top, width, height)
            tf = tx_box.text_frame
            tf.word_wrap = False
            tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

            p = tf.paragraphs[0]
            p.text = el["text"]
            p.alignment = PP_ALIGN.CENTER
            p.font.color.rgb = RGBColor(*el["color"])

            # Font sizing proportional to slide height
            font_pt = max(9, int((el["height"] / img_h) * base_h * 42))
            p.font.size = Pt(font_pt)

            if el.get("is_script", False):
                p.font.name = "Brush Script MT"
                p.font.italic = True
            else:
                p.font.name = "Calibri"

        prs.save(output_pptx)