import numpy as np

def fuse_embeddings(img_emb, text_emb):
    ie = np.array(img_emb).astype(float)
    te = np.array(text_emb).astype(float)
    ie = ie / (np.linalg.norm(ie)+1e-9)
    te = te / (np.linalg.norm(te)+1e-9)
    return np.concatenate([ie, te])
