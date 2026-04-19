# ============================================================
# Brain Tumour Classification - IMPROVED VERSION
# Model: ResNet34 (pretrained) — Targets 90-93% Val Accuracy
# Training Time: ~15-20 min on RTX 2050/3050
#
# Key improvements over v1:
#   - ResNet34 backbone (stronger than ResNet18)
#   - Cosine Annealing LR (better convergence)
#   - Weighted CrossEntropy (handles class imbalance)
#   - Progressive unfreezing (fine-tune backbone after epoch 5)
#   - Stronger augmentation (better generalisation)
#   - Gradient clipping (stable training)
#   - Label smoothing (reduces overconfidence)
# ============================================================

import os
import io
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import time
import glob

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Brain Tumour Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&display=swap');
    html, body, [class*="css"] { font-family: 'Rajdhani', sans-serif; }
    .stApp { background: #050d1a; color: #cdd9f0; }
    .main-title {
        font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 2.6rem;
        color: #00cfff; letter-spacing: 3px; text-transform: uppercase; margin-bottom: 0.1rem;
    }
    .subtitle { font-family: 'Share Tech Mono', monospace; color: #3a6080; font-size: 0.82rem; letter-spacing: 2px; margin-bottom: 1.5rem; }
    .section-header {
        font-family: 'Share Tech Mono', monospace; color: #00cfff; font-size: 0.68rem;
        text-transform: uppercase; letter-spacing: 4px; margin-bottom: 0.8rem;
        border-bottom: 1px solid #0a2a40; padding-bottom: 0.4rem;
    }
    .info-card { background: #081525; border: 1px solid #0a2a40; border-radius: 12px; padding: 1.4rem; margin-bottom: 1rem; }
    .metric-card { background: #081525; border: 1px solid #0a2a40; border-radius: 10px; padding: 1.1rem; text-align: center; }
    .metric-value { font-family: 'Share Tech Mono', monospace; font-size: 1.6rem; font-weight: 700; color: #00cfff; }
    .metric-label { color: #3a6080; font-size: 0.78rem; font-family: 'Share Tech Mono', monospace; letter-spacing: 1px; }
    .prediction-box { border-radius: 14px; padding: 2rem; text-align: center; margin: 1rem 0; }
    .pred-tumor  { background: rgba(255,60,60,0.08);  border: 2px solid #ff3c3c; }
    .pred-normal { background: rgba(0,220,120,0.08);  border: 2px solid #00dc78; }
    .confidence-bar-bg { background: #0a1e30; border-radius: 100px; height: 10px; margin: 0.4rem 0; overflow: hidden; }
    .stTabs [data-baseweb="tab-list"] { background: #081525; border-radius: 10px; padding: 4px; gap: 4px; }
    .stTabs [data-baseweb="tab"] { background: transparent; color: #3a6080; border-radius: 8px; font-family: 'Share Tech Mono', monospace; font-size: 0.82rem; letter-spacing: 1px; }
    .stTabs [aria-selected="true"] { background: #00cfff !important; color: #050d1a !important; }
    .stButton > button { background: #00cfff; color: #050d1a; border: none; border-radius: 8px; font-family: 'Share Tech Mono', monospace; font-weight: 700; font-size: 0.85rem; letter-spacing: 2px; padding: 0.6rem 1.5rem; width: 100%; text-transform: uppercase; }
    .stButton > button:hover { background: #33daff; box-shadow: 0 0 20px rgba(0,207,255,0.3); }
    .stTextInput > div > div > input { background: #081525; border: 1px solid #0a2a40; color: #cdd9f0; border-radius: 8px; font-family: 'Share Tech Mono', monospace; font-size: 0.82rem; }
    .warning-box { background: rgba(255,180,0,0.07); border: 1px solid rgba(255,180,0,0.3); border-radius: 10px; padding: 0.9rem 1.3rem; font-family: 'Share Tech Mono', monospace; font-size: 0.78rem; color: #ffb800; margin: 0.8rem 0; }
    .success-box { background: rgba(0,220,120,0.07); border: 1px solid rgba(0,220,120,0.3); border-radius: 10px; padding: 0.9rem 1.3rem; font-family: 'Share Tech Mono', monospace; font-size: 0.78rem; color: #00dc78; margin: 0.8rem 0; }
    .gpu-badge { display: inline-block; padding: 4px 12px; border-radius: 100px; font-family: 'Share Tech Mono', monospace; font-size: 0.72rem; font-weight: 700; letter-spacing: 1px; }
    .gpu-on  { background: rgba(0,220,120,0.15);  color: #00dc78; border: 1px solid #00dc78; }
    .gpu-off { background: rgba(255,180,0,0.15);  color: #ffb800; border: 1px solid #ffb800; }
    .phase-badge { display: inline-block; padding: 3px 10px; border-radius: 100px; font-family: 'Share Tech Mono', monospace; font-size: 0.7rem; background: rgba(192,132,252,0.15); color: #c084fc; border: 1px solid #c084fc; margin-left: 8px; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CONSTANTS
# ============================================================

CLASS_NAMES  = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']
CLASS_COLORS = {
    'glioma_tumor':     '#ff6060',
    'meningioma_tumor': '#00cfff',
    'no_tumor':         '#00dc78',
    'pituitary_tumor':  '#c084fc',
}
IMG_SIZE    = 224
MODEL_PATH  = "brain_tumor_resnet34.pth"
NUM_CLASSES = 4

# ============================================================
# DEVICE
# ============================================================

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    gpu_name = torch.cuda.get_device_name(0)
else:
    gpu_name = None

# ============================================================
# HEADER
# ============================================================

st.markdown('<div class="main-title">🧠 Brain Tumour Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">// ResNet34 · Improved Accuracy · PyTorch · AMP · ~90-93% Target</div>', unsafe_allow_html=True)

if torch.cuda.is_available():
    st.markdown(f'<span class="gpu-badge gpu-on">⚡ GPU: {gpu_name}</span>'
                f'<span class="phase-badge">🚀 AMP ON</span>', unsafe_allow_html=True)
else:
    st.markdown('<span class="gpu-badge gpu-off">⚠️ CPU Mode — Training will be slow</span>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# MODEL — ResNet34 with better head
# ============================================================

class BrainTumourNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.model = models.resnet34(pretrained=True)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes)
        )

    def freeze_backbone(self):
        for name, param in self.model.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.model(x)

# ============================================================
# DATASET
# ============================================================

class MRIDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples      = []
        self.transform    = transform
        self.class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for ext in ('*.jpg','*.jpeg','*.png','*.JPG','*.JPEG','*.PNG'):
                for fpath in glob.glob(os.path.join(class_dir, ext)):
                    self.samples.append((fpath, self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label

# ============================================================
# TRANSFORMS — Stronger augmentation
# ============================================================

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# ============================================================
# HELPERS
# ============================================================

@st.cache_resource
def load_saved_model():
    try:
        model = BrainTumourNet(num_classes=NUM_CLASSES)
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()
        return model
    except Exception:
        return None


def predict(model, image_pil):
    img_tensor = val_transform(image_pil).unsqueeze(0).to(DEVICE)
    model.eval()
    with torch.no_grad():
        with autocast(enabled=USE_AMP):
            output = model(img_tensor)
        probs = torch.softmax(output, dim=1).cpu().float().numpy()[0]
    return probs


def compute_class_weights(dataset):
    counts = [0] * NUM_CLASSES
    for _, lbl in dataset.samples:
        counts[lbl] += 1
    total   = sum(counts)
    weights = [total / (NUM_CLASSES * c) if c > 0 else 1.0 for c in counts]
    return torch.tensor(weights, dtype=torch.float32).to(DEVICE), counts


def fig_to_buf(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight',
                facecolor='#050d1a', edgecolor='none', dpi=110)
    buf.seek(0)
    return buf


def styled_ax(ax):
    ax.set_facecolor('#081525')
    ax.tick_params(colors='#3a6080')
    for sp in ax.spines.values():
        sp.set_color('#0a2a40')
    ax.yaxis.label.set_color('#3a6080')
    ax.xaxis.label.set_color('#3a6080')
    ax.title.set_color('#cdd9f0')

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "🔬  Tumour Detection",
    "⚙️  Model Training",
    "📊  Model Performance"
])

# ============================================================
# TAB 1 — DETECTION
# ============================================================

with tab1:
    st.markdown('<div class="section-header">Upload MRI Scan</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Drop an MRI image here", type=["jpg","jpeg","png"],
                                label_visibility="collapsed")

    if uploaded:
        model = load_saved_model()
        if model is None:
            st.markdown("""
            <div class="warning-box">
            ⚠️ No trained model found. Please go to <strong>Model Training</strong> tab first.
            </div>""", unsafe_allow_html=True)
        else:
            raw_bytes = uploaded.read()
            image_pil = Image.open(io.BytesIO(raw_bytes)).convert('RGB')

            col_img, col_result = st.columns([1, 1])

            with col_img:
                st.markdown('<div class="section-header">Uploaded MRI</div>', unsafe_allow_html=True)
                st.image(image_pil, use_container_width=True)

            with col_result:
                st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)

                with st.spinner("Analysing MRI..."):
                    probs      = predict(model, image_pil)
                    pred_idx   = int(np.argmax(probs))
                    pred_label = CLASS_NAMES[pred_idx]
                    confidence = float(probs[pred_idx])
                    is_tumor   = pred_label != 'no_tumor'
                    box_cls    = "pred-tumor" if is_tumor else "pred-normal"
                    icon       = "⚠️" if is_tumor else "✅"
                    clr        = "#ff6060" if is_tumor else "#00dc78"

                st.markdown(f"""
                <div class="prediction-box {box_cls}">
                    <div style="font-size:2.8rem;">{icon}</div>
                    <div style="font-family:'Rajdhani',sans-serif; font-weight:700;
                                font-size:1.6rem; color:{clr}; letter-spacing:2px; margin-top:0.5rem;">
                        {pred_label.replace('_',' ').upper()}
                    </div>
                    <div style="color:#3a6080; font-family:'Share Tech Mono',monospace;
                                font-size:0.8rem; margin-top:0.4rem;">
                        Confidence: {confidence:.1%}
                    </div>
                </div>""", unsafe_allow_html=True)

                if confidence < 0.65:
                    st.markdown("""
                    <div class="warning-box">
                    ⚠️ Low confidence — result may not be reliable.
                    Try a clearer MRI image.
                    </div>""", unsafe_allow_html=True)

                st.markdown('<div class="section-header" style="margin-top:1rem;">All Class Probabilities</div>',
                            unsafe_allow_html=True)

                for i, cls in enumerate(CLASS_NAMES):
                    clr_bar = CLASS_COLORS[cls]
                    pct     = float(probs[i]) * 100
                    bold    = "font-weight:700;" if i == pred_idx else ""
                    st.markdown(f"""
                    <div style="margin-bottom:0.6rem;">
                        <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                            <span style="font-family:'Share Tech Mono',monospace;font-size:0.78rem;color:{clr_bar};{bold}">
                                {cls.replace('_',' ').title()}</span>
                            <span style="font-family:'Share Tech Mono',monospace;font-size:0.78rem;color:#3a6080;">
                                {pct:.1f}%</span>
                        </div>
                        <div class="confidence-bar-bg">
                            <div style="width:{max(pct,0.3):.1f}%;height:100%;background:{clr_bar};border-radius:100px;"></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("""
            <div class="warning-box" style="margin-top:1rem;">
            ⚕️ For educational & research purposes only. Not for clinical use.
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="info-card" style="text-align:center;padding:3rem;">
            <div style="font-size:3.5rem;">🧠</div>
            <div style="font-family:'Share Tech Mono',monospace;color:#3a6080;margin-top:1rem;letter-spacing:2px;">
                UPLOAD AN MRI SCAN TO BEGIN ANALYSIS
            </div>
        </div>""", unsafe_allow_html=True)

# ============================================================
# TAB 2 — TRAINING
# ============================================================

with tab2:
    st.markdown('<div class="section-header">Dataset Paths</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        train_path = st.text_input("Training Dataset Path", placeholder="e.g. D:/dataset/train")
    with col2:
        val_path = st.text_input("Validation Dataset Path", placeholder="e.g. D:/dataset/val")

    st.markdown("""
    <div class="success-box">
    ✅ <strong>Recommended for RTX 2050/3050 — targets 90-93% accuracy:</strong><br>
    Epochs: <strong>25</strong> &nbsp;|&nbsp;
    Batch Size: <strong>32</strong> &nbsp;|&nbsp;
    LR: <strong>0.001</strong> &nbsp;|&nbsp;
    Unfreeze at epoch: <strong>6</strong> &nbsp;|&nbsp;
    Est. time: <strong>~15–20 min</strong>
    </div>""", unsafe_allow_html=True)

    col3, col4, col5 = st.columns(3)
    with col3:
        num_epochs = st.slider("Epochs", 10, 40, 25)
    with col4:
        batch_size = st.slider("Batch Size", 16, 64, 32, step=8)
    with col5:
        lr = st.select_slider("Learning Rate",
             options=[0.0001, 0.0005, 0.001, 0.005], value=0.001)

    unfreeze_epoch = st.slider(
        "Unfreeze backbone at epoch", min_value=3, max_value=15, value=6,
        help="Trains only the classifier head first, then unlocks full backbone for fine-tuning"
    )

    st.markdown(f"""
    <div class="info-card">
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.78rem;color:#3a6080;line-height:2;">
    <strong style="color:#00cfff;">What's improved in this version:</strong><br>
    ✅ ResNet34 — stronger than ResNet18, still fast on RTX<br>
    ✅ Progressive unfreezing — trains head first, then full fine-tune at epoch {unfreeze_epoch}<br>
    ✅ Weighted CrossEntropy — handles class imbalance properly<br>
    ✅ Cosine Annealing LR — smooth convergence instead of sharp drops<br>
    ✅ Stronger augmentation — RandomCrop, Erasing, Grayscale, ColorJitter<br>
    ✅ Gradient clipping (max_norm=1.0) — prevents exploding gradients<br>
    ✅ Label smoothing (0.1) — model generalises better<br>
    ✅ Early stopping (patience = 7)
    </div>
    </div>""", unsafe_allow_html=True)

    if st.button("🚀 Start Training"):
        if not train_path or not val_path:
            st.error("Please enter both dataset paths.")
            st.stop()
        if not os.path.exists(train_path):
            st.error(f"Training path not found: {train_path}")
            st.stop()
        if not os.path.exists(val_path):
            st.error(f"Validation path not found: {val_path}")
            st.stop()

        train_ds = MRIDataset(train_path, transform=train_transform)
        val_ds   = MRIDataset(val_path,   transform=val_transform)

        if len(train_ds) == 0:
            st.error("No images found. Folder names must be exactly:\nglioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor")
            st.stop()

        class_weights, class_counts = compute_class_weights(train_ds)

        dist_cols = st.columns(NUM_CLASSES)
        for i, (cls, col) in enumerate(zip(CLASS_NAMES, dist_cols)):
            col.markdown(f"""
            <div class="metric-card" style="border-color:{CLASS_COLORS[cls]}40;">
                <div class="metric-value" style="color:{CLASS_COLORS[cls]};font-size:1.3rem;">{class_counts[i]}</div>
                <div class="metric-label">{cls.replace('_',' ')}</div>
            </div>""", unsafe_allow_html=True)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=2, pin_memory=True, persistent_workers=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=2, pin_memory=True, persistent_workers=True
        )

        st.markdown(f"""
        <div class="success-box">
        ✅ Train: <strong>{len(train_ds)}</strong> &nbsp;|&nbsp;
        Val: <strong>{len(val_ds)}</strong> &nbsp;|&nbsp;
        Batches/epoch: <strong>{len(train_loader)}</strong>
        </div>""", unsafe_allow_html=True)

        with st.spinner("Loading ResNet34..."):
            model = BrainTumourNet(num_classes=NUM_CLASSES).to(DEVICE)
            model.freeze_backbone()

        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=1e-4
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
        scaler    = GradScaler(enabled=USE_AMP)

        best_val_acc = 0.0
        patience_ctr = 0
        PATIENCE     = 7

        train_accs,  val_accs    = [], []
        train_losses, val_losses = [], []

        progress_bar = st.progress(0)
        status_text  = st.empty()
        eta_text     = st.empty()
        phase_text   = st.empty()

        total_start = time.time()

        for epoch in range(num_epochs):

            # Progressive unfreezing
            if epoch == unfreeze_epoch:
                model.unfreeze_backbone()
                optimizer = optim.Adam([
                    {'params': [p for n,p in model.model.named_parameters() if 'fc' not in n],
                     'lr': lr / 10, 'weight_decay': 1e-4},
                    {'params': model.model.fc.parameters(),
                     'lr': lr, 'weight_decay': 1e-3},
                ])
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=num_epochs - unfreeze_epoch, eta_min=1e-6
                )

            phase       = "HEAD ONLY" if epoch < unfreeze_epoch else "FULL FINE-TUNE"
            phase_color = "#c084fc"   if epoch < unfreeze_epoch else "#00cfff"
            phase_text.markdown(
                f"<span style='font-family:Share Tech Mono,monospace;font-size:0.75rem;color:{phase_color};'>"
                f"📍 Phase: {phase}</span>",
                unsafe_allow_html=True
            )

            # TRAIN
            model.train()
            r_loss, correct, total = 0.0, 0, 0
            t0 = time.time()

            for imgs, labels in train_loader:
                imgs   = imgs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=USE_AMP):
                    outputs = model(imgs)
                    loss    = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                r_loss  += loss.item() * imgs.size(0)
                preds    = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)

            scheduler.step()
            tr_loss = r_loss / total
            tr_acc  = correct / total

            # VALIDATE
            model.eval()
            v_loss, v_correct, v_total = 0.0, 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs   = imgs.to(DEVICE, non_blocking=True)
                    labels = labels.to(DEVICE, non_blocking=True)
                    with autocast(enabled=USE_AMP):
                        out  = model(imgs)
                        loss = criterion(out, labels)
                    v_loss    += loss.item() * imgs.size(0)
                    preds      = out.argmax(dim=1)
                    v_correct += (preds == labels).sum().item()
                    v_total   += labels.size(0)

            va_loss = v_loss / v_total
            va_acc  = v_correct / v_total
            elapsed = time.time() - t0

            train_accs.append(tr_acc);    val_accs.append(va_acc)
            train_losses.append(tr_loss); val_losses.append(va_loss)

            elapsed_total = time.time() - total_start
            eta_sec       = (elapsed_total / (epoch + 1)) * (num_epochs - epoch - 1)

            progress_bar.progress((epoch + 1) / num_epochs)
            status_text.markdown(
                f"<span style='font-family:Share Tech Mono,monospace;font-size:0.8rem;color:#3a6080;'>"
                f"Epoch {epoch+1:02d}/{num_epochs} &nbsp;|&nbsp; "
                f"Loss: {tr_loss:.4f} &nbsp; Train Acc: {tr_acc:.4f} &nbsp;|&nbsp; "
                f"<strong style='color:#00cfff;'>Val Acc: {va_acc:.4f}</strong> &nbsp;|&nbsp; "
                f"⏱ {elapsed:.1f}s/epoch</span>",
                unsafe_allow_html=True
            )
            eta_text.markdown(
                f"<span style='font-family:Share Tech Mono,monospace;font-size:0.75rem;color:#c084fc;'>"
                f"⏳ ETA: ~{eta_sec/60:.1f} min &nbsp;|&nbsp; Elapsed: {elapsed_total/60:.1f} min</span>",
                unsafe_allow_html=True
            )

            if va_acc > best_val_acc:
                best_val_acc = va_acc
                torch.save(model.state_dict(), MODEL_PATH)
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= PATIENCE:
                    status_text.markdown(
                        f"<span style='color:#ffb800;font-family:Share Tech Mono,monospace;font-size:0.8rem;'>"
                        f"⏹ Early stopping at epoch {epoch+1} | Best Val Acc: {best_val_acc:.2%}</span>",
                        unsafe_allow_html=True)
                    break

        total_time = (time.time() - total_start) / 60
        st.cache_resource.clear()

        st.markdown(f"""
        <div class="success-box">
        ✅ Training complete in <strong>{total_time:.1f} min</strong> &nbsp;|&nbsp;
        Best Val Accuracy: <strong>{best_val_acc:.2%}</strong> &nbsp;|&nbsp;
        Saved: <code>{MODEL_PATH}</code>
        </div>""", unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        for col, val, lbl in [
            (m1, tr_acc,       "Final Train Acc"),
            (m2, va_acc,       "Final Val Acc"),
            (m3, best_val_acc, "Best Val Acc"),
            (m4, total_time,   "Time (min)"),
        ]:
            fmt = f"{val:.2%}" if lbl != "Time (min)" else f"{val:.1f}"
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{fmt}</div>
                <div class="metric-label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

        # Curves
        st.markdown('<div class="section-header" style="margin-top:2rem;">Training Curves</div>',
                    unsafe_allow_html=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
        fig.patch.set_facecolor('#050d1a')
        for ax in (ax1, ax2): styled_ax(ax)

        ax1.plot(train_accs, color='#00cfff', lw=2, label='Train')
        ax1.plot(val_accs,   color='#ff6060', lw=2, label='Val')
        if unfreeze_epoch < len(train_accs):
            ax1.axvline(x=unfreeze_epoch, color='#c084fc', linestyle='--', lw=1.5, label='Unfreeze')
        ax1.set_title('Accuracy'); ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
        ax1.legend(facecolor='#081525', edgecolor='#0a2a40', labelcolor='#cdd9f0')
        ax1.grid(True, alpha=0.1, color='#0a2a40')

        ax2.plot(train_losses, color='#00cfff', lw=2, label='Train')
        ax2.plot(val_losses,   color='#ff6060', lw=2, label='Val')
        if unfreeze_epoch < len(train_losses):
            ax2.axvline(x=unfreeze_epoch, color='#c084fc', linestyle='--', lw=1.5, label='Unfreeze')
        ax2.set_title('Loss'); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
        ax2.legend(facecolor='#081525', edgecolor='#0a2a40', labelcolor='#cdd9f0')
        ax2.grid(True, alpha=0.1, color='#0a2a40')

        plt.tight_layout()
        st.image(fig_to_buf(fig), use_container_width=True)
        plt.close(fig)

# ============================================================
# TAB 3 — PERFORMANCE
# ============================================================

with tab3:
    st.markdown('<div class="section-header">Evaluate on Test Dataset</div>', unsafe_allow_html=True)
    model_eval = load_saved_model()

    if model_eval is None:
        st.markdown('<div class="warning-box">⚠️ No model found. Please train the model first.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="success-box">✅ Model loaded successfully.</div>', unsafe_allow_html=True)
        test_path = st.text_input("Test Dataset Path", placeholder="e.g. D:/dataset/test", key="test_eval")

        if st.button("📊 Run Evaluation"):
            if not test_path or not os.path.exists(test_path):
                st.error("Invalid test path.")
                st.stop()

            test_ds = MRIDataset(test_path, transform=val_transform)
            if len(test_ds) == 0:
                st.error("No images found in test path.")
                st.stop()

            test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

            with st.spinner("Running evaluation..."):
                all_preds, all_true = [], []
                model_eval.eval()
                with torch.no_grad():
                    for imgs, labels in test_loader:
                        imgs = imgs.to(DEVICE)
                        with autocast(enabled=USE_AMP):
                            out = model_eval(imgs)
                        preds = out.argmax(dim=1).cpu().numpy()
                        all_preds.extend(preds)
                        all_true.extend(labels.numpy())

            y_pred = np.array(all_preds)
            y_true = np.array(all_true)

            overall_acc = np.mean(y_pred == y_true)
            per_cls_acc = []
            for i in range(NUM_CLASSES):
                mask = y_true == i
                per_cls_acc.append(np.mean(y_pred[mask] == i) if mask.sum() > 0 else 0.0)

            st.markdown('<div class="section-header" style="margin-top:1rem;">Summary</div>',
                        unsafe_allow_html=True)
            sm1, sm2, sm3, sm4 = st.columns(4)
            for col, val, lbl in [
                (sm1, overall_acc,      "Overall Accuracy"),
                (sm2, len(test_ds),     "Test Images"),
                (sm3, NUM_CLASSES,      "Classes"),
                (sm4, max(per_cls_acc), "Best Class Acc"),
            ]:
                fmt = f"{val:.2%}" if isinstance(val, float) else str(val)
                col.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{fmt}</div>
                    <div class="metric-label">{lbl}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown('<div class="section-header" style="margin-top:1.5rem;">Per-Class Accuracy</div>',
                        unsafe_allow_html=True)
            cls_cols = st.columns(NUM_CLASSES)
            for i, (cls, col) in enumerate(zip(CLASS_NAMES, cls_cols)):
                clr = CLASS_COLORS[cls]
                col.markdown(f"""
                <div class="metric-card" style="border-color:{clr}40;">
                    <div class="metric-value" style="color:{clr};">{per_cls_acc[i]:.1%}</div>
                    <div class="metric-label">{cls.replace('_',' ').title()}</div>
                </div>""", unsafe_allow_html=True)

            # Confusion Matrix
            st.markdown('<div class="section-header" style="margin-top:2rem;">Confusion Matrix</div>',
                        unsafe_allow_html=True)
            cm = confusion_matrix(y_true, y_pred)
            fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
            fig_cm.patch.set_facecolor('#050d1a')
            ax_cm.set_facecolor('#081525')
            im   = ax_cm.imshow(cm, cmap='Blues')
            cbar = fig_cm.colorbar(im, ax=ax_cm)
            cbar.ax.yaxis.set_tick_params(color='#3a6080')
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#3a6080')
            ticks = np.arange(NUM_CLASSES)
            lbls  = [c.replace('_','\n') for c in CLASS_NAMES]
            ax_cm.set_xticks(ticks); ax_cm.set_xticklabels(lbls, color='#cdd9f0', fontsize=9)
            ax_cm.set_yticks(ticks); ax_cm.set_yticklabels(lbls, color='#cdd9f0', fontsize=9)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax_cm.text(j, i, str(cm[i,j]), ha='center', va='center',
                               color='white' if cm[i,j] > cm.max()/2 else '#cdd9f0',
                               fontsize=12, fontweight='bold')
            ax_cm.set_ylabel('True Label', color='#3a6080', fontsize=10)
            ax_cm.set_xlabel('Predicted Label', color='#3a6080', fontsize=10)
            ax_cm.set_title('Confusion Matrix', color='#cdd9f0', fontsize=12, pad=12)
            ax_cm.spines[:].set_color('#0a2a40')
            plt.tight_layout()
            st.image(fig_to_buf(fig_cm), use_container_width=True)
            plt.close(fig_cm)

            # Classification Report
            st.markdown('<div class="section-header" style="margin-top:2rem;">Classification Report</div>',
                        unsafe_allow_html=True)
            report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
            st.markdown(f"""
            <div class="info-card">
                <pre style="font-family:'Share Tech Mono',monospace;font-size:0.76rem;
                            color:#cdd9f0;white-space:pre-wrap;margin:0;">{report}</pre>
            </div>""", unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("""
<div style="text-align:center;font-family:'Share Tech Mono',monospace;font-size:0.72rem;color:#1a3a50;padding:1rem 0;">
🧠 Brain Tumour Classifier · ResNet34 · Progressive Unfreezing · PyTorch · AMP · College Project<br>
<span style="color:#0f2a3a;">⚕️ For educational & research purposes only.</span>
</div>""", unsafe_allow_html=True)