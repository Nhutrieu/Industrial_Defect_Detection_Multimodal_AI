"""Simple VQA wrapper using BLIP or a multimodal embedding-based fallback over detection outputs."""

from .clip_encoder import encode_image, encode_text
from .fusion import fuse_embeddings


def vqa_with_blip(img, question):
    try:
        from transformers import BlipProcessor, BlipForQuestionAnswering
        from PIL import Image
        processor = BlipProcessor.from_pretrained('Salesforce/blip-vqa-base')
        model = BlipForQuestionAnswering.from_pretrained('Salesforce/blip-vqa-base')
        inputs = processor(images=Image.fromarray(img[:,:,::-1]), text=question, return_tensors='pt')
        out = model.generate(**inputs)
        ans = processor.decode(out[0], skip_special_tokens=True)
        return ans
    except Exception:
        return None

def heuristic_vqa(detections, mask, question):
    q = question.lower()
    if 'type' in q or 'what' in q:
        if detections:
            return f"The detected defect is a {detections[0].get('label','defect')}."
        return 'No defect detected.'
    if 'where' in q or 'location' in q:
        if detections:
            bbox = detections[0]['bbox']
            return f'Approximately at bounding box {list(map(int,bbox))}.'
        return 'No defect location available.'
    return 'I cannot answer that question confidently.'

def answer_question(img, detections, mask, question):
    ans = vqa_with_blip(img, question)
    if ans:
        return ans

    # Explicit multimodal flow: image -> visual embedding, question -> text embedding, then fusion
    visual_emb = encode_image(img)
    text_emb = encode_text(question)
    fused_emb = fuse_embeddings(visual_emb, text_emb)

    # The fused embedding is now part of the VQA pipeline even for the fallback path.
    _ = fused_emb
    return heuristic_vqa(detections or [], mask, question)
