import os
import numpy as np
import pandas as pd
import librosa
import parselmouth
from parselmouth.praat import call
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from scipy import stats
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import joblib
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

EMOTION_LABELS = {1: 'Happy', 2: 'Sad', 3: 'Angry', 4: 'Surprise', 5: 'Neutral'}
DATASET_PATH = 'Bangla_SER'
MODELS_DIR = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)

def parse_filename(filename):
    parts = filename.replace('.wav', '').split('-')
    return {
        'emotion': int(parts[2]),
        'intensity': int(parts[3]),
        'statement': int(parts[4]),
        'repetition': int(parts[5]),
        'actor': int(parts[6])
    }

def extract_utterance_features(audio_path):
    y, sr = librosa.load(audio_path, sr=22050)
    sound = parselmouth.Sound(audio_path)

    pitch = call(sound, "To Pitch", 0.0, 75, 600)
    pitch_values = pitch.selected_array['frequency']
    pitch_values = pitch_values[pitch_values != 0]

    intensity = call(sound, "To Intensity", 75, 0.0, "yes")
    intensity_values = intensity.values[0]
    intensity_values = intensity_values[intensity_values != 0]

    formants = call(sound, "To Formant (burg)", 0.0, 5, 5500, 0.025, 50)

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    # Voice quality features
    try:
        point_process = call(sound, "To PointProcess (periodic, cc)", 75, 600)
        jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    except:
        jitter = 0

    try:
        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)
    except:
        hnr = 0

    # Spectral features
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    spectral_flatness = librosa.feature.spectral_flatness(y=y)

    features = {
        'pitch_mean': np.mean(pitch_values) if len(pitch_values) > 0 else 0,
        'pitch_std': np.std(pitch_values) if len(pitch_values) > 0 else 0,
        'pitch_min': np.min(pitch_values) if len(pitch_values) > 0 else 0,
        'pitch_max': np.max(pitch_values) if len(pitch_values) > 0 else 0,
        'pitch_range': (np.max(pitch_values) - np.min(pitch_values)) if len(pitch_values) > 0 else 0,
        'intensity_mean': np.mean(intensity_values) if len(intensity_values) > 0 else 0,
        'intensity_std': np.std(intensity_values) if len(intensity_values) > 0 else 0,
        'intensity_max': np.max(intensity_values) if len(intensity_values) > 0 else 0,
        'intensity_min': np.min(intensity_values) if len(intensity_values) > 0 else 0,
        'speech_rate': len(pitch_values) / sound.duration if sound.duration > 0 else 0,
        'duration': sound.duration,
        'jitter': jitter if not np.isnan(jitter) else 0,
        'hnr': hnr if not np.isnan(hnr) else 0,
        'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(y)),
        'spectral_centroid': np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
        'spectral_rolloff': np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        'spectral_bandwidth': np.mean(spectral_bandwidth),
        'spectral_contrast': np.mean(spectral_contrast),
        'spectral_flatness': np.mean(spectral_flatness),
    }

    for i in range(3):
        try:
            formant_values = call(formants, "Get value at time", i+1, sound.duration/2, "Hertz", "Linear")
            features[f'formant_{i+1}_mean'] = formant_values if formant_values else 0
            features[f'formant_{i+1}_std'] = 0
        except:
            features[f'formant_{i+1}_mean'] = 0
            features[f'formant_{i+1}_std'] = 0

    for i in range(20):
        features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
        features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])

    return features

def extract_phoneme_features(audio_path, num_segments=20):
    y, sr = librosa.load(audio_path, sr=22050)
    sound = parselmouth.Sound(audio_path)

    segment_length = len(y) // num_segments
    phoneme_features = []

    for i in range(num_segments):
        start_idx = i * segment_length
        end_idx = (i + 1) * segment_length if i < num_segments - 1 else len(y)
        segment = y[start_idx:end_idx]

        start_time = start_idx / sr
        end_time = end_idx / sr

        if len(segment) < 100:
            phoneme_features.append(np.zeros(15))
            continue

        segment_sound = sound.extract_part(from_time=start_time, to_time=end_time, preserve_times=False)

        try:
            pitch = call(segment_sound, "To Pitch", 0.0, 75, 600)
            pitch_values = pitch.selected_array['frequency']
            pitch_values = pitch_values[pitch_values != 0]

            intensity = call(segment_sound, "To Intensity", 75, 0.0, "yes")
            intensity_values = intensity.values[0]
            intensity_values = intensity_values[intensity_values != 0]

            formants = call(segment_sound, "To Formant (burg)", 0.0, 5, 5500, 0.025, 50)

            features = [
                np.mean(pitch_values) if len(pitch_values) > 0 else 0,
                np.std(pitch_values) if len(pitch_values) > 0 else 0,
                np.mean(intensity_values) if len(intensity_values) > 0 else 0,
                segment_sound.duration,
                np.mean(librosa.feature.zero_crossing_rate(segment)),
            ]

            for j in range(2):
                try:
                    formant_val = call(formants, "Get value at time", j+1, segment_sound.duration/2, "Hertz", "Linear")
                    features.extend([formant_val if formant_val else 0, 0])
                except:
                    features.extend([0, 0])

            mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=5)
            mfcc_means = np.mean(mfcc, axis=1)
            if len(mfcc_means) < 5:
                mfcc_means = np.pad(mfcc_means, (0, 5 - len(mfcc_means)), 'constant')
            features.extend(mfcc_means[:5].tolist())

            if len(features) != 15:
                features = features + [0] * (15 - len(features))
            phoneme_features.append(features[:15])
        except Exception as e:
            phoneme_features.append(np.zeros(15).tolist())

    return np.array(phoneme_features)

def perform_statistical_tests(data, feature_names):
    """
    Perform t-tests with Bonferroni correction to identify statistically significant features
    """
    print("\n" + "="*80)
    print("STATISTICAL SIGNIFICANCE TESTING (T-tests with Bonferroni Correction)")
    print("="*80)

    # Extract features and labels
    features_array = np.array([d['utterance'] for d in data])
    labels_array = np.array([d['label'] for d in data])

    # Create DataFrame for easier analysis
    df = pd.DataFrame(features_array, columns=feature_names)
    df['emotion'] = [EMOTION_LABELS[l+1] for l in labels_array]

    num_features = len(feature_names)
    num_emotions = len(EMOTION_LABELS)
    num_comparisons = num_features * (num_emotions * (num_emotions - 1)) // 2
    bonferroni_alpha = 0.05 / num_comparisons

    print(f"\nNumber of features: {num_features}")
    print(f"Number of pairwise emotion comparisons: {(num_emotions * (num_emotions - 1)) // 2}")
    print(f"Total comparisons: {num_comparisons}")
    print(f"Bonferroni-corrected alpha: {bonferroni_alpha:.6f}")

    significant_features = {}

    for feat_idx, feat in enumerate(feature_names):
        feat_significant = False
        comparisons = []

        # Get feature values for each emotion
        emotion_groups = {}
        for emotion_id, emotion_name in EMOTION_LABELS.items():
            label_idx = emotion_id - 1
            emotion_groups[emotion_name] = features_array[labels_array == label_idx, feat_idx]

        # Perform pairwise t-tests
        emotions_list = list(EMOTION_LABELS.values())
        for i in range(len(emotions_list)):
            for j in range(i+1, len(emotions_list)):
                group1 = emotion_groups[emotions_list[i]]
                group2 = emotion_groups[emotions_list[j]]

                t_stat, p_value = ttest_ind(group1, group2)

                if p_value < bonferroni_alpha:
                    feat_significant = True
                    comparisons.append({
                        'emotion1': emotions_list[i],
                        'emotion2': emotions_list[j],
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'mean1': np.mean(group1),
                        'mean2': np.mean(group2)
                    })

        if feat_significant:
            significant_features[feat] = comparisons

    print(f"\n{len(significant_features)} out of {num_features} features show statistically significant differences")
    print("\nTop 10 Most Significant Features:")
    print("-" * 80)

    # Sort by number of significant comparisons
    sorted_features = sorted(significant_features.items(), key=lambda x: len(x[1]), reverse=True)

    for idx, (feat, comparisons) in enumerate(sorted_features[:10], 1):
        print(f"\n{idx}. {feat}")
        print(f"   Significant in {len(comparisons)} emotion pairs:")
        for comp in comparisons[:3]:  # Show top 3 comparisons
            print(f"      {comp['emotion1']} vs {comp['emotion2']}: "
                  f"t={comp['t_statistic']:.3f}, p={comp['p_value']:.2e}, "
                  f"means={comp['mean1']:.3f} vs {comp['mean2']:.3f}")

    # Save results
    stats_df = []
    for feat, comparisons in significant_features.items():
        for comp in comparisons:
            stats_df.append({
                'feature': feat,
                'emotion1': comp['emotion1'],
                'emotion2': comp['emotion2'],
                't_statistic': comp['t_statistic'],
                'p_value': comp['p_value'],
                'mean1': comp['mean1'],
                'mean2': comp['mean2']
            })

    stats_df = pd.DataFrame(stats_df)
    stats_df.to_csv(os.path.join(MODELS_DIR, 'statistical_tests.csv'), index=False)
    print(f"\nStatistical test results saved to {os.path.join(MODELS_DIR, 'statistical_tests.csv')}")

    return significant_features, df

def analyze_feature_importance(data, feature_names):
    """
    Use Random Forest to determine feature importance
    """
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE ANALYSIS (Random Forest)")
    print("="*80)

    X = np.array([d['utterance'] for d in data])
    y = np.array([d['label'] for d in data])

    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    # Get feature importance
    importance = rf.feature_importances_
    indices = np.argsort(importance)[::-1]

    print(f"\nRandom Forest Accuracy: {rf.score(X, y)*100:.2f}%")
    print("\nTop 20 Most Important Features:")
    print("-" * 80)
    print(f"{'Rank':<6} {'Feature':<35} {'Importance':<12}")
    print("-" * 80)

    for i in range(min(20, len(feature_names))):
        idx = indices[i]
        print(f"{i+1:<6} {feature_names[idx]:<35} {importance[idx]:.6f}")

    # Create visualization
    plt.figure(figsize=(12, 8))
    top_n = 20
    top_indices = indices[:top_n]
    plt.barh(range(top_n), importance[top_indices])
    plt.yticks(range(top_n), [feature_names[i] for i in top_indices])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Feature Importances (Random Forest)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Save feature importance
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    importance_df.to_csv(os.path.join(MODELS_DIR, 'feature_importance.csv'), index=False)

    print(f"\nFeature importance plot saved to {os.path.join(MODELS_DIR, 'feature_importance.png')}")
    print(f"Feature importance data saved to {os.path.join(MODELS_DIR, 'feature_importance.csv')}")

    return importance_df, rf

def visualize_feature_distributions(df, significant_features):
    """
    Visualize distributions of top significant features across emotions
    """
    print("\n" + "="*80)
    print("GENERATING FEATURE DISTRIBUTION VISUALIZATIONS")
    print("="*80)

    # Get top 6 most significant features
    sorted_features = sorted(significant_features.items(), key=lambda x: len(x[1]), reverse=True)
    top_features = [feat for feat, _ in sorted_features[:6]]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, feat in enumerate(top_features):
        ax = axes[idx]
        for emotion in EMOTION_LABELS.values():
            data = df[df['emotion'] == emotion][feat]
            ax.hist(data, alpha=0.5, label=emotion, bins=20)
        ax.set_xlabel(feat)
        ax.set_ylabel('Frequency')
        ax.set_title(f'{feat} Distribution by Emotion')
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'feature_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Feature distribution plots saved to {os.path.join(MODELS_DIR, 'feature_distributions.png')}")

class BanglaSERDataset(Dataset):
    def __init__(self, data):
        self.utterance_features = torch.FloatTensor(np.array([d['utterance'] for d in data]))
        self.phoneme_features = torch.FloatTensor(np.array([d['phoneme'] for d in data]))
        self.labels = torch.LongTensor(np.array([d['label'] for d in data]))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.utterance_features[idx], self.phoneme_features[idx], self.labels[idx]

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output):
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)
        return context_vector, attention_weights

class ExplainableSERModel(nn.Module):
    def __init__(self, utterance_dim, phoneme_dim, hidden_dim=128, num_classes=5):
        super(ExplainableSERModel, self).__init__()

        self.utterance_encoder = nn.Sequential(
            nn.Linear(utterance_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.phoneme_lstm = nn.LSTM(phoneme_dim, hidden_dim, num_layers=2,
                                     batch_first=True, bidirectional=True, dropout=0.3)

        self.attention = AttentionLayer(hidden_dim * 2)

        self.classifier = nn.Sequential(
            nn.Linear(128 + hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, utterance_features, phoneme_features):
        utterance_encoded = self.utterance_encoder(utterance_features)

        lstm_out, _ = self.phoneme_lstm(phoneme_features)
        phoneme_context, attention_weights = self.attention(lstm_out)

        combined = torch.cat([utterance_encoded, phoneme_context], dim=1)
        output = self.classifier(combined)

        return output, attention_weights

def load_dataset():
    print("Loading dataset...")
    data = []

    for actor_dir in tqdm(sorted(os.listdir(DATASET_PATH))):
        if not actor_dir.startswith('Actor'):
            continue

        actor_path = os.path.join(DATASET_PATH, actor_dir)
        if not os.path.isdir(actor_path):
            continue

        for filename in os.listdir(actor_path):
            if not filename.endswith('.wav'):
                continue

            audio_path = os.path.join(actor_path, filename)
            metadata = parse_filename(filename)

            try:
                utterance_features = extract_utterance_features(audio_path)
                phoneme_features = extract_phoneme_features(audio_path)

                data.append({
                    'utterance': list(utterance_features.values()),
                    'phoneme': phoneme_features,
                    'label': metadata['emotion'] - 1,
                    'filename': filename
                })
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue

    return data

def train_model(model, train_loader, val_loader, epochs=50, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for utterance, phoneme, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            utterance, phoneme, labels = utterance.to(device), phoneme.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs, _ = model(utterance, phoneme)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_acc = 100. * train_correct / train_total
        avg_train_loss = train_loss/len(train_loader)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for utterance, phoneme, labels in val_loader:
                utterance, phoneme, labels = utterance.to(device), phoneme.to(device), labels.to(device)
                outputs, _ = model(utterance, phoneme)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100. * val_correct / val_total
        avg_val_loss = val_loss/len(val_loader)
        scheduler.step(avg_val_loss)

        # Store history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'best_model.pth'))
            print(f"Saved best model with validation accuracy: {best_val_acc:.2f}%")

    # Save training history
    with open(os.path.join(MODELS_DIR, 'training_history.pkl'), 'wb') as f:
        pickle.dump(history, f)

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history['train_acc'], label='Train Acc')
    ax2.plot(history['val_acc'], label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return model

def evaluate_model_detailed(model, data_loader, device='cpu'):
    """
    Perform detailed evaluation including confusion matrix and per-class metrics
    """
    print("\n" + "="*80)
    print("DETAILED MODEL EVALUATION")
    print("="*80)

    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for utterance, phoneme, labels in data_loader:
            utterance, phoneme, labels = utterance.to(device), phoneme.to(device), labels.to(device)
            outputs, _ = model(utterance, phoneme)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=list(EMOTION_LABELS.values()),
                yticklabels=list(EMOTION_LABELS.values()))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Classification Report
    target_names = list(EMOTION_LABELS.values())
    report = classification_report(all_labels, all_preds, target_names=target_names, output_dict=True)

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    # Compute UAR (Unweighted Average Recall)
    uar = np.mean([report[emotion]['recall'] for emotion in target_names])
    print(f"\nUnweighted Average Recall (UAR): {uar*100:.2f}%")

    # Compute Macro F1
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    print(f"Macro F1-Score: {macro_f1*100:.2f}%")

    # Save evaluation metrics
    eval_results = {
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'uar': uar,
        'macro_f1': macro_f1,
        'predictions': all_preds.tolist(),
        'true_labels': all_labels.tolist(),
        'probabilities': all_probs.tolist()
    }

    with open(os.path.join(MODELS_DIR, 'evaluation_results.pkl'), 'wb') as f:
        pickle.dump(eval_results, f)

    print(f"\nConfusion matrix saved to {os.path.join(MODELS_DIR, 'confusion_matrix.png')}")
    print(f"Evaluation results saved to {os.path.join(MODELS_DIR, 'evaluation_results.pkl')}")

    return eval_results

def visualize_learned_representations(model, data_loader, device='cpu'):
    """
    Use t-SNE to visualize learned feature representations
    """
    print("\n" + "="*80)
    print("VISUALIZING LEARNED REPRESENTATIONS (t-SNE)")
    print("="*80)

    model.eval()
    all_utterance_encoded = []
    all_phoneme_encoded = []
    all_combined = []
    all_labels = []

    with torch.no_grad():
        for utterance, phoneme, labels in data_loader:
            utterance, phoneme = utterance.to(device), phoneme.to(device)

            # Get intermediate representations
            utterance_encoded = model.utterance_encoder(utterance)
            lstm_out, _ = model.phoneme_lstm(phoneme)
            phoneme_context, _ = model.attention(lstm_out)
            combined = torch.cat([utterance_encoded, phoneme_context], dim=1)

            all_utterance_encoded.append(utterance_encoded.cpu().numpy())
            all_phoneme_encoded.append(phoneme_context.cpu().numpy())
            all_combined.append(combined.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_utterance_encoded = np.vstack(all_utterance_encoded)
    all_phoneme_encoded = np.vstack(all_phoneme_encoded)
    all_combined = np.vstack(all_combined)
    all_labels = np.array(all_labels)

    # Create t-SNE plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Utterance features
    print("Computing t-SNE for utterance features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    utterance_tsne = tsne.fit_transform(all_utterance_encoded)

    for label_idx, emotion in EMOTION_LABELS.items():
        label_idx_adjusted = label_idx - 1
        mask = all_labels == label_idx_adjusted
        axes[0].scatter(utterance_tsne[mask, 0], utterance_tsne[mask, 1],
                       label=emotion, alpha=0.6, s=20)
    axes[0].set_title('Utterance-Level Features (t-SNE)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Phoneme features
    print("Computing t-SNE for phoneme features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    phoneme_tsne = tsne.fit_transform(all_phoneme_encoded)

    for label_idx, emotion in EMOTION_LABELS.items():
        label_idx_adjusted = label_idx - 1
        mask = all_labels == label_idx_adjusted
        axes[1].scatter(phoneme_tsne[mask, 0], phoneme_tsne[mask, 1],
                       label=emotion, alpha=0.6, s=20)
    axes[1].set_title('Phoneme-Level Features (t-SNE)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Combined features
    print("Computing t-SNE for combined features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    combined_tsne = tsne.fit_transform(all_combined)

    for label_idx, emotion in EMOTION_LABELS.items():
        label_idx_adjusted = label_idx - 1
        mask = all_labels == label_idx_adjusted
        axes[2].scatter(combined_tsne[mask, 0], combined_tsne[mask, 1],
                       label=emotion, alpha=0.6, s=20)
    axes[2].set_title('Combined Features (t-SNE)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'tsne_visualization.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"t-SNE visualization saved to {os.path.join(MODELS_DIR, 'tsne_visualization.png')}")

    # Save embeddings
    embeddings_data = {
        'utterance_tsne': utterance_tsne,
        'phoneme_tsne': phoneme_tsne,
        'combined_tsne': combined_tsne,
        'labels': all_labels
    }

    with open(os.path.join(MODELS_DIR, 'tsne_embeddings.pkl'), 'wb') as f:
        pickle.dump(embeddings_data, f)

    print(f"t-SNE embeddings saved to {os.path.join(MODELS_DIR, 'tsne_embeddings.pkl')}")

if __name__ == '__main__':
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    # Load dataset
    data = load_dataset()
    print(f"Loaded {len(data)} samples")

    # Get feature names before scaling
    feature_names = list(data[0]['utterance'].keys()) if isinstance(data[0]['utterance'], dict) else \
                    [f'feature_{i}' for i in range(len(data[0]['utterance']))]

    # Convert to list if dict
    for d in data:
        if isinstance(d['utterance'], dict):
            d['utterance'] = list(d['utterance'].values())

    # Perform statistical tests BEFORE scaling
    print("\nPerforming statistical significance testing...")
    significant_features, features_df = perform_statistical_tests(data, feature_names)

    # Analyze feature importance
    print("\nAnalyzing feature importance...")
    importance_df, rf_model = analyze_feature_importance(data, feature_names)

    # Visualize feature distributions
    print("\nVisualizing feature distributions...")
    visualize_feature_distributions(features_df, significant_features)

    # Split data
    train_data, val_data = train_test_split(data, test_size=0.2, random_state=42, stratify=[d['label'] for d in data])

    # Scale features
    utterance_scaler = StandardScaler()
    train_utterances = np.array([d['utterance'] for d in train_data])
    utterance_scaler.fit(train_utterances)

    for d in train_data:
        d['utterance'] = utterance_scaler.transform([d['utterance']])[0]
    for d in val_data:
        d['utterance'] = utterance_scaler.transform([d['utterance']])[0]

    joblib.dump(utterance_scaler, os.path.join(MODELS_DIR, 'utterance_scaler.pkl'))

    phoneme_scaler = StandardScaler()
    train_phonemes = np.array([d['phoneme'] for d in train_data]).reshape(-1, 15)
    phoneme_scaler.fit(train_phonemes)

    for d in train_data:
        d['phoneme'] = phoneme_scaler.transform(d['phoneme'])
    for d in val_data:
        d['phoneme'] = phoneme_scaler.transform(d['phoneme'])

    joblib.dump(phoneme_scaler, os.path.join(MODELS_DIR, 'phoneme_scaler.pkl'))

    # Save feature names
    with open(os.path.join(MODELS_DIR, 'feature_names.pkl'), 'wb') as f:
        pickle.dump(feature_names, f)

    # Create datasets and dataloaders
    train_dataset = BanglaSERDataset(train_data)
    val_dataset = BanglaSERDataset(val_data)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    utterance_dim = len(train_data[0]['utterance'])
    phoneme_dim = train_data[0]['phoneme'].shape[1]

    # Create and configure model
    model = ExplainableSERModel(utterance_dim, phoneme_dim, hidden_dim=128, num_classes=5).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    model_config = {
        'utterance_dim': utterance_dim,
        'phoneme_dim': phoneme_dim,
        'hidden_dim': 128,
        'num_classes': 5
    }
    with open(os.path.join(MODELS_DIR, 'model_config.pkl'), 'wb') as f:
        pickle.dump(model_config, f)

    # Train model
    print("\nStarting training...")
    model = train_model(model, train_loader, val_loader, epochs=10, device=device)

    # Load best model for evaluation
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'best_model.pth')))

    # Detailed evaluation
    print("\nPerforming detailed evaluation on validation set...")
    eval_results = evaluate_model_detailed(model, val_loader, device=device)

    # Visualize learned representations
    print("\nVisualizing learned feature representations...")
    visualize_learned_representations(model, val_loader, device=device)

    print("\n" + "="*80)
    print("TRAINING AND ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nAll results saved in '{MODELS_DIR}/' directory:")
    print("  - best_model.pth: Trained model weights")
    print("  - model_config.pkl: Model configuration")
    print("  - utterance_scaler.pkl, phoneme_scaler.pkl: Feature scalers")
    print("  - feature_names.pkl: Feature names")
    print("  - statistical_tests.csv: T-test results with Bonferroni correction")
    print("  - feature_importance.csv/.png: Random Forest feature importance")
    print("  - feature_distributions.png: Feature distribution plots")
    print("  - training_curves.png: Training/validation loss and accuracy")
    print("  - confusion_matrix.png: Confusion matrix")
    print("  - evaluation_results.pkl: Detailed evaluation metrics")
    print("  - tsne_visualization.png: t-SNE plots of learned features")
    print("  - tsne_embeddings.pkl: t-SNE embedding coordinates")
    print("  - training_history.pkl: Training history data")
    print("\nYou can now run the Streamlit app to visualize and interact with the results!")
