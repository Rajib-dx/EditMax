from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN


class PPTXCompiler:
    @staticmethod
    def compile(img_dims, bg_path: str, text_elements: list, visual_assets: list, output_pptx: str):
        img_w, img_h = img_dims
        prs = Presentation()

        base_w = 10.0
        base_h = (img_h / float(img_w)) * base_w
        prs.slide_width = Inches(base_w)
        prs.slide_height = Inches(base_h)

        slide = prs.slides.add_slide(prs.slide_layouts[6])

        # Layer 0: Restored Background Canvas
        slide.shapes.add_picture(
            bg_path, Inches(0), Inches(0), width=prs.slide_width, height=prs.slide_height
        )

        # Layer 1: Floating Transparent Visual Assets (Hero + Logos)
        for asset in visual_assets:
            a_left = Inches((asset["x"] / float(img_w)) * base_w)
            a_top = Inches((asset["y"] / float(img_h)) * base_h)
            a_w = Inches((asset["width"] / float(img_w)) * base_w)
            a_h = Inches((asset["height"] / float(img_h)) * base_h)
            slide.shapes.add_picture(asset["path"], a_left, a_top, width=a_w, height=a_h)

        # Layer 2: In-Place Editable Text Boxes
        for el in text_elements:
            left = Inches((el["x"] / float(img_w)) * base_w)
            top = Inches((el["y"] / float(img_h)) * base_h)
            width = Inches((el["width"] / float(img_w)) * base_w * 1.12)
            height = Inches((el["height"] / float(img_h)) * base_h * 1.15)

            tx_box = slide.shapes.add_textbox(left, top, width, height)
            tf = tx_box.text_frame
            tf.word_wrap = False
            tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

            p = tf.paragraphs[0]
            p.text = el["text"]
            p.alignment = PP_ALIGN.CENTER
            p.font.color.rgb = RGBColor(*el["color"])

            font_pt = max(9, int((el["height"] / float(img_h)) * base_h * 46))
            p.font.size = Pt(font_pt)
            p.font.name = "Arial"

        prs.save(output_pptx)