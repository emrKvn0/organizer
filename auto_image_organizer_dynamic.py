import os
import time
import shutil
import threading
from watchdog.observers import Observer
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from PIL import Image
import numpy as np
import logging
import re
from pathlib import Path

# CLIP imports
try:
    import torch
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    logging.warning("CLIP not available, falling back to filename-based classification")

# Clustering imports
try:
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.metrics import silhouette_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available, clustering disabled")

# TensorFlow imports (fallback)
try:
    import tensorflow as tf
    import tensorflow_hub as hub
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

# Set up logging to file only (production mode)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "image_organizer.log"))
    ]
)
logger = logging.getLogger(__name__)

class ImageOrganizerHandler(FileSystemEventHandler):
    def __init__(self, downloads_path, categories_path):
        super(ImageOrganizerHandler, self).__init__()
        self.downloads_path = downloads_path
        self.categories_path = categories_path
        
        # Set device for CLIP
        if CLIP_AVAILABLE:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu"
        
        self.model, self.preprocess = self.load_model()
        
        # Unsupervised clustering için
        self.embeddings_cache = {}  # Görüntü embeddings cache
        self.clusters = None  # KMeans cluster model
        self.category_map = {}  # Küme ID -> Kategori adı
        self.cluster_threshold = 0.4  # Yeni küme oluşturma threshold
        self.known_categories = set(['Others'])  # Başlangıçta sadece Others
        
        # Initialize Others folder
        others_path = os.path.join(self.categories_path, 'Others')
        if not os.path.exists(others_path):
            os.makedirs(others_path)
        
        # Mevcut görüntüleri cluster'la (background'da)
        if CLIP_AVAILABLE and self.model is not None:
            threading.Thread(target=self.build_initial_clusters, daemon=True).start()
    
    def load_model(self):
        """Load CLIP model (preferred) or TensorFlow model (fallback)"""
        # Try CLIP first
        if CLIP_AVAILABLE:
            try:
                logger.info(f"Loading CLIP model (device: {self.device})...")
                model, preprocess = clip.load("ViT-B/32", device=self.device)
                logger.info("CLIP model loaded successfully")
                return model, preprocess
            except Exception as e:
                logger.error(f"Error loading CLIP model: {e}")
                logger.warning("Falling back to TensorFlow model...")
        
        # Fallback to TensorFlow
        if TENSORFLOW_AVAILABLE:
            try:
                logger.info("Loading TensorFlow model...")
                model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=True)
                logger.info("TensorFlow model loaded successfully")
                return model, None
            except Exception as e:
                logger.error(f"Error loading TensorFlow model: {e}")
        
        logger.warning("No model loaded, running in filename-only mode")
        return None, None

    def classify_image(self, image_path):
        """Unsupervised classification: CLIP embeddings ile küme atama"""
        if not CLIP_AVAILABLE or self.model is None or self.preprocess is None:
            return self.classify_by_filename(image_path)
        
        try:
            # Get CLIP embedding
            emb = self.get_clip_embedding(image_path)
            if emb is None:
                return self.classify_by_filename(image_path)
            
            # Embedding'i numpy array'e çevir
            emb_np = emb.cpu().numpy().flatten().reshape(1, -1)
            
            # Eğer henüz cluster yoksa, kategori adı üret
            if self.clusters is None:
                new_cat = self.generate_category_name_from_embedding(emb_np[0])
                if new_cat not in self.known_categories:
                    self.known_categories.add(new_cat)
                    category_path = os.path.join(self.categories_path, new_cat)
                    if not os.path.exists(category_path):
                        os.makedirs(category_path)
                logger.info(f"Unsupervised: '{new_cat}' category created (no clusters yet)")
                return new_cat
            
            # En yakın küme bul
            cluster_id = self.clusters.predict(emb_np)[0]
            distance = np.linalg.norm(emb_np - self.clusters.cluster_centers_[cluster_id])
            
            # Eğer uzaksa yeni küme oluştur
            if distance > self.cluster_threshold:
                new_cat = self.generate_category_name_from_embedding(emb_np[0])
                if new_cat not in self.known_categories:
                    self.known_categories.add(new_cat)
                    category_path = os.path.join(self.categories_path, new_cat)
                    if not os.path.exists(category_path):
                        os.makedirs(category_path)
                logger.info(f"Unsupervised: '{new_cat}' category created (distance: {distance:.3f} > {self.cluster_threshold})")
                return new_cat
            
            # Mevcut kümeden kategori al
            category = self.category_map.get(cluster_id, 'Others')
            logger.info(f"Unsupervised: assigned to cluster {cluster_id} -> '{category}' (distance: {distance:.3f})")
            
            # Kategori klasörünü oluştur
            if category not in self.known_categories:
                self.known_categories.add(category)
            category_path = os.path.join(self.categories_path, category)
            if not os.path.exists(category_path):
                os.makedirs(category_path)
            
            return category
            
        except Exception as e:
            logger.error(f"Error in unsupervised classification: {e}")
            return self.classify_by_filename(image_path)
    
    def get_clip_embedding(self, image_path):
        """CLIP embedding çıkar"""
        if not CLIP_AVAILABLE or self.model is None or self.preprocess is None:
            return None
        
        # Cache kontrolü
        if image_path in self.embeddings_cache:
            return self.embeddings_cache[image_path]
        
        try:
            image = Image.open(image_path)
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.model.encode_image(image_input)
                # Normalize
                features = features / features.norm(dim=-1, keepdim=True)
            
            # Cache'e ekle
            self.embeddings_cache[image_path] = features
            return features
            
        except Exception as e:
            logger.error(f"Embedding extraction error: {e}")
            return None
    
    def generate_category_name_from_embedding(self, embedding):
        """Embedding'den kategori adı üret - gelişmiş dinamik kategori seçimi"""
        if not CLIP_AVAILABLE or self.model is None:
            return "Others"
        
        # Kapsamlı prompt listesi - spesifik kategoriler daha fazla öncelik alır
        all_prompts = [
            # ========== ÇOK SPESİFİK KATEGORİLER (EN YÜKSEK ÖNCELİK) ==========
            # Samurai/Warrior - çok spesifik
            "a samurai warrior", "a warrior with sword", "a samurai fighter",
            "a japanese samurai", "a warrior preparing to strike",
            
            # Games - çok spesifik
            "a league of legends champion", "a video game character",
            "a game screenshot from league of legends", "a MOBA game character",
            "a champion from league of legends", "garen from league of legends",
            "a yordle from league of legends", "a teemo from league of legends",
            
            # Pixel Art - çok spesifik
            "pixel art style", "8-bit pixel art", "pixelated art",
            "retro pixel art", "sprite art style",
            
            # Anime/Manga - çok spesifik
            "anime style artwork", "manga illustration", "anime character",
            "japanese anime art", "anime drawing style",
            
            # Animals - çok spesifik
            "a husky dog", "a cute dog", "a golden retriever",
            "a persian cat", "a siamese cat", "a wild cat",
            
            # People - çok spesifik
            "a portrait photo", "a close-up face", "a professional portrait",
            "a man with beard", "a woman with long hair", "a child smiling",
            
            # ========== ORTA SPESİFİKLİK KATEGORİLER ==========
            # People - orta spesifik
            "a photo of a face", "a photo of a portrait", "a photo of someone",
            "a photo of a man", "a photo of a woman", "a photo of a child",
            "a person standing", "a person sitting",
            
            # Animals - orta spesifik
            "a photo of a dog", "a photo of a cat", "a photo of a pet",
            "a cute animal", "a wild animal",
            
            # Nature - orta spesifik
            "a mountain landscape", "a forest scene", "a beach view",
            "a sunset sky", "a flower field", "a waterfall",
            
            # Vehicles - orta spesifik
            "a photo of a car", "a sports car", "a motorcycle",
            "a racing car", "a luxury car",
            
            # Food - orta spesifik
            "a delicious meal", "a plate of food", "a restaurant dish",
            "sushi on a plate", "a pizza slice",
            
            # Art/Drawing - orta spesifik
            "a digital art", "an illustration", "a cartoon drawing",
            "a sketch artwork", "a fantasy art",
            
            # Buildings - orta spesifik
            "a modern building", "a skyscraper", "an architectural structure",
            "a historic building", "a castle",
            
            # Technology - orta spesifik
            "a computer setup", "a laptop computer", "a gaming PC",
            "a smartphone", "an electronic device",
            
            # Sports - orta spesifik
            "a basketball game", "a football match", "an athlete running",
            "sports equipment", "a soccer ball",
            
            # Clothing - orta spesifik
            "fashion clothing", "a stylish outfit", "designer clothes",
            "casual wear", "formal attire",
            
            # Games - orta spesifik
            "a video game screenshot", "a game scene", "game graphics",
            "a PC game interface", "a mobile game",
            
            # ========== GENEL KATEGORİLER (DÜŞÜK ÖNCELİK) ==========
            "a photo of nature", "a photo of a landscape",
            "a photo of an animal", "a photo of wildlife",
            "a photo of a person", "a photo of a human", "a photo of people",
            "a photo of a vehicle", "a photo of food",
            "a photo of art", "a photo of a building",
            "a photo of technology", "a photo of sports",
            "a photo of clothing", "a photo of a game",
            
            # En genel
            "miscellaneous", "general"
        ]
        
        # Prompt'lardan kategori eşleştirme
        prompt_to_category = {
            # Samurai/Warrior
            "a samurai warrior": "Samurai", "a warrior with sword": "Samurai",
            "a samurai fighter": "Samurai", "a japanese samurai": "Samurai",
            "a warrior preparing to strike": "Samurai",
            
            # Games - çok spesifik
            "a league of legends champion": "Games",
            "a video game character": "Games",
            "a game screenshot from league of legends": "Games",
            "a MOBA game character": "Games",
            "a champion from league of legends": "Games",
            "garen from league of legends": "Games",
            "a yordle from league of legends": "Games",
            "a teemo from league of legends": "Games",
            
            # Pixel Art
            "pixel art style": "Pixel Art", "8-bit pixel art": "Pixel Art",
            "pixelated art": "Pixel Art", "retro pixel art": "Pixel Art",
            "sprite art style": "Pixel Art",
            
            # Anime/Manga
            "anime style artwork": "Çizim", "manga illustration": "Çizim",
            "anime character": "Çizim", "japanese anime art": "Çizim",
            "anime drawing style": "Çizim",
            
            # Animals - çok spesifik
            "a husky dog": "Animals", "a cute dog": "Animals",
            "a golden retriever": "Animals", "a persian cat": "Animals",
            "a siamese cat": "Animals", "a wild cat": "Animals",
            
            # People - çok spesifik
            "a portrait photo": "People", "a close-up face": "People",
            "a professional portrait": "People", "a man with beard": "People",
            "a woman with long hair": "People", "a child smiling": "People",
            
            # People - orta
            "a photo of a face": "People", "a photo of a portrait": "People",
            "a photo of someone": "People", "a person standing": "People",
            "a person sitting": "People", "a photo of a man": "People",
            "a photo of a woman": "People", "a photo of a child": "People",
            
            # Animals - orta
            "a photo of a dog": "Animals", "a photo of a cat": "Animals",
            "a photo of a pet": "Animals", "a cute animal": "Animals",
            "a wild animal": "Animals",
            
            # Nature - orta
            "a mountain landscape": "Nature", "a forest scene": "Nature",
            "a beach view": "Nature", "a sunset sky": "Nature",
            "a flower field": "Nature", "a waterfall": "Nature",
            
            # Vehicles - orta
            "a photo of a car": "Vehicles", "a sports car": "Vehicles",
            "a motorcycle": "Vehicles", "a racing car": "Vehicles",
            "a luxury car": "Vehicles",
            
            # Food - orta
            "a delicious meal": "Food", "a plate of food": "Food",
            "a restaurant dish": "Food", "sushi on a plate": "Food",
            "a pizza slice": "Food",
            
            # Art/Drawing - orta
            "a digital art": "Çizim", "an illustration": "Çizim",
            "a cartoon drawing": "Çizim", "a sketch artwork": "Çizim",
            "a fantasy art": "Çizim",
            
            # Buildings - orta
            "a modern building": "Buildings", "a skyscraper": "Buildings",
            "an architectural structure": "Buildings",
            "a historic building": "Buildings", "a castle": "Buildings",
            
            # Technology - orta
            "a computer setup": "Technology", "a laptop computer": "Technology",
            "a gaming PC": "Technology", "a smartphone": "Technology",
            "an electronic device": "Technology",
            
            # Sports - orta
            "a basketball game": "Sports", "a football match": "Sports",
            "an athlete running": "Sports", "sports equipment": "Sports",
            "a soccer ball": "Sports",
            
            # Clothing - orta
            "fashion clothing": "Clothing", "a stylish outfit": "Clothing",
            "designer clothes": "Clothing", "casual wear": "Clothing",
            "formal attire": "Clothing",
            
            # Games - orta
            "a video game screenshot": "Games", "a game scene": "Games",
            "game graphics": "Games", "a PC game interface": "Games",
            "a mobile game": "Games",
            
            # Genel kategoriler
            "a photo of nature": "Nature", "a photo of a landscape": "Nature",
            "a photo of an animal": "Animals", "a photo of wildlife": "Animals",
            "a photo of a person": "People", "a photo of a human": "People",
            "a photo of people": "People",
            "a photo of a vehicle": "Vehicles",
            "a photo of food": "Food",
            "a photo of art": "Çizim",
            "a photo of a building": "Buildings",
            "a photo of technology": "Technology",
            "a photo of sports": "Sports",
            "a photo of clothing": "Clothing",
            "a photo of a game": "Games",
            
            # En genel
            "miscellaneous": "Others", "general": "Others"
        }
        
        # Spesifiklik seviyeleri (weight çarpanları)
        very_specific_prompts = set([
            "a samurai warrior", "a warrior with sword", "a samurai fighter",
            "a japanese samurai", "a warrior preparing to strike",
            "a league of legends champion", "a video game character",
            "a game screenshot from league of legends", "a MOBA game character",
            "a champion from league of legends", "garen from league of legends",
            "a yordle from league of legends", "a teemo from league of legends",
            "pixel art style", "8-bit pixel art", "pixelated art",
            "retro pixel art", "sprite art style",
            "anime style artwork", "manga illustration", "anime character",
            "japanese anime art", "anime drawing style",
            "a husky dog", "a cute dog", "a golden retriever",
            "a persian cat", "a siamese cat", "a wild cat",
            "a portrait photo", "a close-up face", "a professional portrait"
        ])
        
        medium_specific_prompts = set([
            "a photo of a face", "a photo of a portrait", "a photo of someone",
            "a photo of a man", "a photo of a woman", "a photo of a child",
            "a photo of a dog", "a photo of a cat", "a photo of a pet",
            "a video game screenshot", "a game scene", "game graphics",
            "a mountain landscape", "a forest scene", "a beach view",
            "a photo of a car", "a sports car", "a motorcycle"
        ])
        
        try:
            text_inputs = clip.tokenize(all_prompts).to(self.device)
            with torch.no_grad():
                text_features = self.model.encode_text(text_inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                
                # Embedding ile similarity hesapla
                emb_tensor = torch.tensor(embedding).to(self.device).reshape(1, -1)
                similarity = (100.0 * emb_tensor @ text_features.T).softmax(dim=-1)
                
                # Top-10'a bak (daha fazla kategori çeşitliliği için)
                top_k = min(10, len(all_prompts))
                probs, indices = similarity[0].topk(top_k)
                probs = probs.cpu().numpy()
                indices = indices.cpu().numpy()
                
                # Kategori bazında en yüksek skorları topla (spesifiklik ağırlıklarıyla)
                category_scores = {}  # category -> (adjusted_score, original_score, prompt, specificity_level)
                
                for idx, prob in zip(indices, probs):
                    prompt = all_prompts[idx]
                    category = prompt_to_category.get(prompt, "Others")
                    
                    # Spesifiklik seviyesine göre weight belirle
                    if prompt in very_specific_prompts:
                        weight = 2.5  # Çok spesifik -> çok yüksek öncelik
                        specificity = "very_specific"
                    elif prompt in medium_specific_prompts:
                        weight = 1.5  # Orta spesifik -> yüksek öncelik
                        specificity = "medium_specific"
                    else:
                        weight = 1.0  # Genel -> normal öncelik
                        specificity = "general"
                    
                    adjusted_score = prob * weight
                    
                    # Her kategori için en yüksek skoru tut
                    # Spesifik prompt'lar tercih edilir
                    if category not in category_scores:
                        category_scores[category] = (adjusted_score, prob, prompt, specificity)
                    else:
                        current_adjusted, current_prob, current_prompt, current_spec = category_scores[category]
                        
                        # Eğer yeni skor daha yüksekse veya daha spesifikse tercih et
                        if (adjusted_score > current_adjusted) or \
                           (specificity == "very_specific" and current_spec != "very_specific") or \
                           (specificity == "medium_specific" and current_spec == "general"):
                            category_scores[category] = (adjusted_score, prob, prompt, specificity)
                
                # En yüksek skorlu kategoriyi seç
                if not category_scores:
                    return "Others"
                
                best_category = max(category_scores.items(), key=lambda x: x[1][0])
                category = best_category[0]
                best_score_info = best_category[1]
                best_adjusted_score = best_score_info[0]
                best_original_score = best_score_info[1]
                best_prompt = best_score_info[2]
                specificity_level = best_score_info[3]
                
                # Minimum threshold kontrolü - eğer en yüksek skor çok düşükse Others
                min_threshold = 0.08  # Minimum %8 güven
                if best_original_score < min_threshold:
                    logger.info(f"Low confidence score ({best_original_score:.3f} < {min_threshold}), using Others")
                    return "Others"
                
                logger.info(f"Category: {category} detected ({specificity_level}, "
                          f"original_score: {best_original_score:.3f}, "
                          f"adjusted_score: {best_adjusted_score:.3f}, "
                          f"prompt: {best_prompt})")
                
                return self._map_category_to_turkish(category)
                
        except Exception as e:
            logger.error(f"Category name generation error: {e}")
            return "Others"
    
    def _map_category_to_turkish(self, category):
        """Kategori adını Türkçe'ye çevir"""
        category_map = {
            "People": "Kisi",
            "Animals": "Hayvan",
            "Nature": "Doga",
            "Vehicles": "Araba",
            "Food": "Yemek",
            "Art": "Çizim",
            "Çizim": "Çizim",  # Anime/Manga için
            "Buildings": "Bina",
            "Technology": "Teknoloji",
            "Sports": "Spor",
            "Clothing": "Giysi",
            "Games": "Oyun",
            "Samurai": "Samurai",  # Samurai kategorisi
            "Pixel Art": "Pixel Art",  # Pixel Art kategorisi
            "Others": "Others"
        }
        return category_map.get(category, category)
    
    def build_initial_clusters(self):
        """Başlangıçta Images klasöründeki tüm görüntüleri cluster'la"""
        if not SKLEARN_AVAILABLE:
            logger.warning("scikit-learn not available, unsupervised clustering disabled")
            return
        
        try:
            all_images = self.get_all_images_in_categories()
            if len(all_images) < 3:  # Minimum 3 görüntü gerekiyor
                logger.info("Yeterli görüntü yok (minimum 3), unsupervised clustering atlanıyor")
                return
            
            logger.info(f"Building clusters from {len(all_images)} existing images...")
            
            # Embeddings topla
            embeddings = []
            image_paths = []
            
            for img_path in all_images:
                emb = self.get_clip_embedding(img_path)
                if emb is not None:
                    embeddings.append(emb.cpu().numpy().flatten())
                    image_paths.append(img_path)
            
            if len(embeddings) < 3:
                logger.info("Yeterli embedding yok, clustering atlanıyor")
                return
            
            embeddings = np.array(embeddings)
            
            # Otomatik küme sayısı (silhouette score ile optimize et)
            best_k = self.find_best_k(embeddings, max_k=min(15, len(embeddings) // 2))
            
            logger.info(f"Clustering with {best_k} clusters...")
            kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            self.clusters = kmeans
            self.category_map = self.assign_category_names(cluster_labels, image_paths)
            
            logger.info(f"Unsupervised clustering tamamlandı: {best_k} küme oluşturuldu")
            
        except Exception as e:
            logger.error(f"Error building initial clusters: {e}")
    
    def find_best_k(self, embeddings, max_k=10):
        """En iyi küme sayısını bul (silhouette score ile)"""
        if not SKLEARN_AVAILABLE or len(embeddings) < 4:
            # Basit heuristik: sqrt(n_samples)
            k = max(2, int(np.sqrt(len(embeddings))))
            return min(k, max_k)
        
        best_k = 2
        best_score = -1
        
        for k in range(2, min(max_k + 1, len(embeddings) // 2 + 1)):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                score = silhouette_score(embeddings, labels)
                
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception:
                continue
        
        return max(2, best_k)
    
    def assign_category_names(self, labels, image_paths):
        """Kümelere isim ata (her küme için representative embedding'den kategori bul)"""
        category_map = {}
        
        for cluster_id in set(labels):
            cluster_indices = [i for i, label in enumerate(labels) if label == cluster_id]
            
            if cluster_indices and len(cluster_indices) > 0:
                # Küme ortancası embedding
                cluster_embs = []
                for i in cluster_indices[:5]:  # İlk 5'i kullan (performans için)
                    emb = self.get_clip_embedding(image_paths[i])
                    if emb is not None:
                        cluster_embs.append(emb.cpu().numpy().flatten())
                
                if cluster_embs:
                    centroid = np.mean(cluster_embs, axis=0)
                    cat_name = self.generate_category_name_from_embedding(centroid)
                    category_map[cluster_id] = cat_name
                    logger.info(f"Cluster {cluster_id} -> '{cat_name}' ({len(cluster_indices)} images)")
        
        return category_map
    
    def get_all_images_in_categories(self):
        """Tüm kategori klasörlerindeki görüntüleri listele"""
        all_images = []
        
        if not os.path.exists(self.categories_path):
            return all_images
        
        for category in os.listdir(self.categories_path):
            cat_path = os.path.join(self.categories_path, category)
            if os.path.isdir(cat_path):
                for file in os.listdir(cat_path):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp')):
                        all_images.append(os.path.join(cat_path, file))
        
        return all_images

    def normalize_label_for_category(self, label):
        """Convert ImageNet labels to appropriate folder names using dynamic semantic matching"""
        # Convert to title case and remove special characters
        # Replace underscores and spaces with underscores for folder naming
        category = label.replace('_', ' ').replace('-', ' ').title()
        # Remove special characters but keep spaces
        category = re.sub(r'[^\w\s]', '', category)
        # Replace spaces with underscores for folder names
        category = category.replace(' ', '_')
        
        # Dinamik kategori eşleştirme - keyword-based matching
        # Her kategorinin temsil eden anahtar kelimeleri
        category_keywords = {
            'Hayvan': ['animal', 'dog', 'cat', 'bird', 'fish', 'lion', 'tiger', 'elephant', 'wild', 'pet', 
                      'puppy', 'kitten', 'anemone', 'goldfish', 'zebra', 'horse', 'bear', 'wolf', 'deer', 
                      'rabbit', 'mouse', 'rat', 'squirrel', 'snake', 'lizard', 'turtle', 'frog', 'spider', 
                      'insect', 'bee', 'butterfly'],
            'Samurai': ['warrior', 'samurai', 'sword', 'swordsman', 'ninja', 'knight', 'fighter', 'combat'],
            'Oyun': ['game', 'gaming', 'video', 'joystick', 'console', 'arcade', 'play'],
            'Doga': ['nature', 'landscape', 'forest', 'mountain', 'beach', 'ocean', 'sky', 'flower', 
                    'tree', 'river', 'valley', 'sandbar', 'coast', 'cliff', 'hill', 'desert', 'jungle',
                    'meadow', 'field', 'lake', 'pond', 'waterfall', 'sunset', 'sunrise', 'cloud', 'grass'],
            'Araba': ['car', 'automobile', 'vehicle', 'motorcycle', 'truck', 'van', 'suv', 'sedan',
                     'sports car', 'race car', 'taxi', 'bus', 'limousine'],
            'Ucak': ['airplane', 'aeroplane', 'aircraft', 'plane', 'jet', 'helicopter', 'drone'],
            'Tekne': ['boat', 'ship', 'yacht', 'sailboat', 'cruise', 'ferry', 'submarine'],
            'Bisiklet': ['bicycle', 'bike', 'cycling', 'cycle'],
            'Tren': ['train', 'railway', 'locomotive', 'subway', 'metro'],
            'Muzik': ['musical', 'instrument', 'guitar', 'piano', 'violin', 'drums', 'music', 'song'],
            'Kisi': ['person', 'man', 'woman', 'child', 'face', 'human', 'people', 'portrait', 'people'],
            'Yemek': ['food', 'pizza', 'hamburger', 'sushi', 'meal', 'restaurant', 'dining', 'cuisine',
                     'cooking', 'recipe', 'breakfast', 'lunch', 'dinner', 'snack', 'fruit', 'vegetable'],
            'Bina': ['building', 'skyscraper', 'house', 'church', 'castle', 'bridge', 'altar', 'pedestal',
                    'architecture', 'structure', 'tower', 'monument', 'temple', 'mosque', 'cathedral'],
            'Bilgisayar': ['computer', 'laptop', 'desktop', 'pc', 'mac', 'monitor', 'keyboard', 'mouse'],
            'Telefon': ['cellphone', 'mobile', 'phone', 'smartphone', 'iphone', 'android'],
            'Spor': ['sports', 'football', 'soccer', 'basketball', 'tennis', 'ski', 'snowboard', 
                    'surfboard', 'swimming', 'athletic', 'exercise', 'fitness', 'gym'],
            'Giysi': ['clothing', 'shirt', 'jeans', 'dress', 'sneaker', 'heel', 'sleeping bag', 'jacket',
                     'pants', 'shoes', 'boots', 'hat', 'cap', 'gloves', 'scarf'],
            'Aksesuar': ['watch', 'handbag', 'backpack', 'umbrella', 'jewelry', 'ring', 'necklace', 'bracelet'],
            'Çizim': ['comic', 'cartoon', 'art', 'drawing', 'illustration', 'sketch', 'painting', 'artist'],
        }
        
        # Etiketi küçük harfe çevir ve kelimelerine ayır
        label_lower = label.lower().replace('_', ' ').replace('-', ' ')
        label_words = set(label_lower.split())
        
        # Her kategori için benzerlik skoru hesapla
        best_category = None
        best_score = 0
        
        for cat, keywords in category_keywords.items():
            score = 0
            # Doğrudan eşleşme kontrolü
            for keyword in keywords:
                if keyword in label_lower:
                    score += 2  # Anahtar kelime eşleşmesi daha yüksek skor
                elif any(kw in label_lower for kw in keyword.split()):
                    score += 1  # Kısmi eşleşme
            
            # Kelime benzerliği kontrolü (basit string matching)
            for word in label_words:
                if word in keywords:
                    score += 1
            
            if score > best_score:
                best_score = score
                best_category = cat
        
        # Eğer yeterli benzerlik bulunduysa, o kategoriyi döndür
        if best_score >= 1 and best_category:
            logger.info(f"Dynamic match: '{label}' -> '{best_category}' (score: {best_score})")
            return best_category
        
        # Statik mapping - özel durumlar için (fallback)
        category_mapping = {
            # Hayvanlar
            'African_Elephant': 'Hayvan',
            'Tusker': 'Hayvan',
            'Lion': 'Hayvan',
            'Tiger': 'Hayvan',
            'Dog': 'Hayvan',
            'Cat': 'Hayvan',
            'Bird': 'Hayvan',
            'Wild': 'Hayvan',
            'Puppy': 'Hayvan',
            'Kitten': 'Hayvan',
            'Anemone_Fish': 'Hayvan',
            'Goldfish': 'Hayvan',
            
            # Samurai/Savaş
            'Warrior': 'Samurai',
            'Samurai': 'Samurai',
            'Swordsman': 'Samurai',
            
            # Oyunlar
            'Video_Game': 'Oyun',
            'Joystick': 'Oyun',
            
            # Doğa
            'Landscape': 'Doga',
            'Forest': 'Doga',
            'Mountain': 'Doga',
            'Beach': 'Doga',
            'Ocean': 'Doga',
            'Sky': 'Doga',
            'Flower': 'Doga',
            'Tree': 'Doga',
            'River': 'Doga',
            'Valley': 'Doga',
            'Sandbar': 'Doga',
            'Coast': 'Doga',
            'Cliff': 'Doga',
            
            # Araçlar
            'Car': 'Araba',
            'Automobile': 'Araba',
            'Vehicle': 'Araba',
            'Motorcycle': 'Araba',
            'Airplane': 'Ucak',
            'Aeroplane': 'Ucak',
            'Boat': 'Tekne',
            'Ship': 'Tekne',
            'Bicycle': 'Bisiklet',
            'Bus': 'Otobus',
            'Truck': 'Kamyon',
            'Train': 'Tren',
            
            # Müzik
            'Musical_Instrument': 'Muzik',
            'Guitar': 'Muzik',
            'Piano': 'Muzik',
            
            # İnsanlar
            'Person': 'Kisi',
            'Man': 'Kisi',
            'Woman': 'Kisi',
            'Child': 'Kisi',
            'Face': 'Kisi',
            
            # Yemek
            'Food': 'Yemek',
            'Pizza': 'Yemek',
            'Hamburger': 'Yemek',
            'Sushi': 'Yemek',
            
            # Binalar/Mimari
            'Building': 'Bina',
            'Skyscraper': 'Bina',
            'House': 'Bina',
            'Church': 'Bina',
            'Castle': 'Bina',
            'Bridge': 'Koprü',
            'Altar': 'Bina',
            'Pedestal': 'Bina',
            
            # Teknoloji
            'Computer': 'Bilgisayar',
            'Laptop': 'Bilgisayar',
            'Desktop_Computer': 'Bilgisayar',
            'Cellphone': 'Telefon',
            'Mobile_Phone': 'Telefon',
            'Cellular_Telephone': 'Telefon',
            
            # Spor
            'Sports_Equipment': 'Spor',
            'Football': 'Spor',
            'Soccer_Ball': 'Spor',
            'Basketball': 'Spor',
            'Tennis_Ball': 'Spor',
            'Ski': 'Spor',
            'Snowboard': 'Spor',
            'Surfboard': 'Spor',
            'Swimming_Trunk': 'Spor',
            
            # Giysiler
            'Clothing': 'Giysi',
            'T-Shirt': 'Giysi',
            'Jeans': 'Giysi',
            'Dress': 'Giysi',
            'Sneaker': 'Giysi',
            'High_Heel': 'Giysi',
            'Sleeping_Bag': 'Giysi',
            
            # Aksesuarlar
            'Watch': 'Aksesuar',
            'Handbag': 'Aksesuar',
            'Backpack': 'Aksesuar',
            'Umbrella': 'Aksesuar',
            
            # Çizim/Sanat (ImageNet'te pixel art yok, ama bazı etiketler çizime yakın olabilir)
            'Comic_Book': 'Çizim',
            'Cartoon': 'Çizim',
        }
        
        # Statik mapping kontrolü (özel durumlar için)
        if category in category_mapping:
            return category_mapping[category]
        
        # Eğer dinamik eşleşme bulunamadıysa ve statik mapping'de de yoksa
        # Çok spesifik etiketleri 'Others' yap
        if len(category) > 25 or '_' in category:
            logger.info(f"No match found for '{label}', using 'Others'")
            return 'Others'
        
        # Kısa ve anlamlı görünen etiketleri direkt kullan (ama bu nadir)
        if len(category) <= 15 and category.count('_') == 0:
            logger.info(f"Using normalized label '{category}' for '{label}'")
            return category
        
        # Varsayılan olarak 'Others'
        logger.info(f"No match found for '{label}', using 'Others'")
        return 'Others'

    def classify_by_filename(self, image_path):
        """Classify image based on filename if TensorFlow model fails"""
        filename = os.path.basename(image_path).lower()
        
        logger.info(f"Classifying {filename} based on filename")
        
        # Anlamsız kelimeleri filtrele
        meaningless_words = ['undefined', 'null', 'empty', 'temp', 'tmp', 'untitled', 'unknown', 
                             'image', 'photo', 'picture', 'download', 'copy', 'new', 'old', 'file', 
                             'jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff', 'webp', 'result', 'stylize',
                             'resulat', 'resolut', 'low', 'high']
        
        # Ana kategori keyword'leri (öncelik sırasına göre)
        # Pixel Art ve benzeri türler
        if any(keyword in filename for keyword in ['pixel', 'pix', '8bit', '8-bit', 'low_res', 'lowres']):
            if any(keyword in filename for keyword in ['art', 'style', 'draw', 'illustration']):
                return 'Pixel Art'
            return 'Pixel Art'
        
        # Anime ve çizim türleri
        if any(keyword in filename for keyword in ['anime', 'manga', 'cartoon', 'draw', 'illustration', 'artwork']):
            return 'Çizim'
        
        # Spesifik kategoriler
        if any(keyword in filename for keyword in ['samurai', 'warrior', 'sword', 'katana', 'japanese', 'ninja']):
            return 'Samurai'
        elif any(keyword in filename for keyword in ['game', 'gaming', 'league', 'lol', 'garen', 'teemo', 'oyun', 'yordle', 'champion', 'videogame']):
            return 'Oyun'
        elif any(keyword in filename for keyword in ['dog', 'cat', 'bird', 'animal', 'wild', 'pet', 'hayvan', 'puppy', 'kitten']):
            return 'Hayvan'
        elif any(keyword in filename for keyword in ['nature', 'landscape', 'mountain', 'forest', 'tree', 'river', 'sky', 'doga', 'beach', 'flower', 'sunset', 'sunrise']):
            return 'Doga'
        elif any(keyword in filename for keyword in ['car', 'araba', 'oto', 'vehicle', 'automobile', 'motorcycle', 'truck']):
            return 'Araba'
        elif any(keyword in filename for keyword in ['portrait', 'face', 'person', 'man', 'woman', 'people', 'human']):
            return 'Kisi'
        elif any(keyword in filename for keyword in ['food', 'yemek', 'pizza', 'burger', 'sushi', 'meal']):
            return 'Yemek'
        else:
            # Dosya adından anlamlı kelimeleri çıkar
            import re
            words = re.findall(r'\b(\w{4,})\b', filename)  # 4+ karakterli kelimeler
            
            # Anlamsız kelimeleri filtrele
            meaningful_words = [w for w in words if w not in meaningless_words]
            
            # Eğer anlamlı kelime yoksa, 'Others' döndür
            if not meaningful_words:
                logger.info(f"No meaningful keywords found in filename, using 'Others' category")
                return 'Others'
            
            # İlk anlamlı kelimeyi kullan, ama çok uzun/karmaşık değilse
            first_word = meaningful_words[0]
            
            # Çok uzun veya karmaşık kelimeler için 'Others' kullan
            if len(first_word) > 20 or '_' in first_word or '-' in first_word:
                logger.info(f"Filename too complex ({first_word}), using 'Others' category")
                return 'Others'
            
            # Normalize the category name
            category = first_word.title()
            
            # Add to known categories if it's new
            if category not in self.known_categories:
                logger.info(f"New category from filename: {category}")
                self.known_categories.add(category)
            
            return category

    def on_created(self, event: FileSystemEvent):
        """Handle file creation events in the Downloads folder"""
        file_path = event.src_path
        filename = os.path.basename(file_path).lower()

        logger.info(f"File created event: {filename} at {file_path}")

        if event.is_directory:
            logger.info(f"Ignoring directory: {filename}")
            return

        # Check if this is a temporary file that might become an image later
        if filename.endswith('.tmp') or '.' not in filename:
            logger.info(f"Temporary/unknown file detected: {filename}, will monitor for conversion")
            # Start monitoring this temp file for potential conversion to image
            self.monitor_temp_file(file_path)
            return

        # Only process image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']
        if any(filename.endswith(ext) for ext in image_extensions):
            logger.info(f"New image detected: {filename} at {file_path}")

            # Small delay for file system sync
            time.sleep(0.3)

            # Check if file exists and is accessible
            if os.path.exists(file_path):
                logger.info(f"File exists, checking stability...")
                # Verify the file is not being written to by checking if its size remains stable
                if self.wait_for_file_stable(file_path, timeout=30):  # Increased timeout to 30 seconds
                    logger.info(f"File stabilized, processing {filename}")
                    try:
                        category = self.classify_image(file_path)
                        logger.info(f"Classified {filename} as {category}")

                        # Move the file to the appropriate category folder
                        self.move_image(file_path, category, filename)
                    except Exception as e:
                        logger.error(f"Error processing file {file_path}: {e}")
                else:
                    logger.warning(f"File {filename} did not stabilize in size, skipping...")
            else:
                logger.warning(f"File {file_path} does not exist after creation event")
        else:
            logger.info(f"Ignoring non-image file: {filename} (supported: {image_extensions})")

    def on_modified(self, event: FileSystemEvent):
        """Handle file modification events (useful for temp file to real file conversion)"""
        if event.is_directory:
            return

        file_path = event.src_path
        filename = os.path.basename(file_path).lower()

        # Only process image files that are being modified
        image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']
        if any(filename.endswith(ext) for ext in image_extensions):
            logger.info(f"File modified event: {filename} at {file_path}")

            # Small delay for file system sync
            time.sleep(0.2)

            # Check if file exists and is stable
            if os.path.exists(file_path):
                if self.wait_for_file_stable(file_path, timeout=10):  # Shorter timeout for modified files
                    logger.info(f"Modified file {filename} is now stable, processing")
                    try:
                        category = self.classify_image(file_path)
                        logger.info(f"Classified {filename} as {category}")
                        self.move_image(file_path, category, filename)
                    except Exception as e:
                        logger.error(f"Error processing modified file {file_path}: {e}")
                else:
                    logger.debug(f"Modified file {filename} still not stable")

    def monitor_temp_file(self, temp_path):
        """Monitor a temporary file to see if it gets converted to an image file"""
        try:
            # Wait a bit for potential file conversion
            time.sleep(2)

            # Check if the temp file still exists and if there are any image files that might be the result
            if os.path.exists(temp_path):
                # Temp file still exists, might be a real temp file or still downloading
                logger.debug(f"Temp file {temp_path} still exists, not monitoring further")
                return

            # Check if any image files were created recently in the same directory
            downloads_dir = os.path.dirname(temp_path)
            current_files = set(os.listdir(downloads_dir)) if os.path.exists(downloads_dir) else set()

            # Look for image files that weren't there before (this is a simple approach)
            image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']
            for filename in current_files:
                if any(filename.lower().endswith(ext) for ext in image_extensions):
                    file_path = os.path.join(downloads_dir, filename)
                    # Check if this file is recent (created within last 10 seconds)
                    if time.time() - os.path.getctime(file_path) < 10:
                        logger.info(f"Detected image file {filename} that might have been converted from temp file")
                        # Process this file
                        if self.wait_for_file_stable(file_path, timeout=15):
                            try:
                                category = self.classify_image(file_path)
                                logger.info(f"Classified {filename} as {category}")
                                self.move_image(file_path, category, filename.lower())
                            except Exception as e:
                                logger.error(f"Error processing converted file {file_path}: {e}")
                        break

        except Exception as e:
            logger.error(f"Error monitoring temp file {temp_path}: {e}")

    def wait_for_file_stable(self, file_path, timeout=30):
        """
        Wait for a file to have a stable size (indicating download completion)
        Returns True if the file size stabilized within the timeout, False otherwise
        """
        start_time = time.time()
        stable_count = 0
        required_stable_checks = 2  # Need 2 consecutive stable checks (faster)

        while time.time() - start_time < timeout:
            try:
                size1 = os.path.getsize(file_path)
                time.sleep(0.2)  # Faster check interval
                size2 = os.path.getsize(file_path)

                if size1 == size2 and size1 > 100:  # File size stabilized and reasonably large
                    stable_count += 1
                    logger.info(f"File size stable check {stable_count}/{required_stable_checks}: {size1} bytes")
                    if stable_count >= required_stable_checks:
                        logger.info(f"File size stabilized at {size1} bytes after {stable_count} checks")
                        return True
                else:
                    stable_count = 0  # Reset if not stable
                    logger.debug(f"File size changed: {size1} -> {size2}")
            except (OSError, FileNotFoundError) as e:
                # File may still be being written or temporarily inaccessible
                logger.debug(f"File access error during stability check: {e}")
                stable_count = 0
                time.sleep(0.3)

        logger.warning(f"File {file_path} did not stabilize within {timeout} seconds")
        return False

    def move_image(self, file_path, category, filename):
        """Move the image to the appropriate category folder"""
        try:
            destination_folder = os.path.join(self.categories_path, category)

            # Create category folder if it doesn't exist
            if not os.path.exists(destination_folder):
                os.makedirs(destination_folder)
                logger.info(f"Created new category folder: {category}")

            # Ensure the category folder is writable
            if not os.access(self.categories_path, os.W_OK) or not os.access(destination_folder, os.W_OK):
                logger.error(f"Destination folder {destination_folder} is not writable")
                return

            destination_path = os.path.join(destination_folder, filename)

            # Handle duplicate filenames by adding a number
            if os.path.exists(destination_path):
                name, ext = os.path.splitext(filename)
                counter = 1
                while os.path.exists(os.path.join(destination_folder, f"{name}_{counter}{ext}")):
                    counter += 1
                destination_path = os.path.join(destination_folder, f"{name}_{counter}{ext}")
                logger.info(f"Renamed {filename} to {os.path.basename(destination_path)} to avoid conflicts")

            # Attempt to move the file
            shutil.move(file_path, destination_path)
            
            # Verify the file was moved successfully
            if os.path.exists(destination_path):
                logger.info(f"Successfully moved {filename} to {category} folder")
                
                # Verify the source file no longer exists
                if not os.path.exists(file_path):
                    logger.info(f"Verified {filename} no longer exists in Downloads")
                else:
                    logger.warning(f"Source file {file_path} still exists after move")
            else:
                logger.error(f"Destination file {destination_path} does not exist after move attempt")
                
        except PermissionError as e:
            logger.error(f"Permission error moving {file_path} to {category}: {e}")
            logger.info("This might be because the file is still open in another application")
        except FileNotFoundError as e:
            logger.error(f"File not found error moving {file_path} to {category}: {e}")
        except Exception as e:
            logger.error(f"Unexpected error moving {file_path} to {category}: {e}")

def main():
    # Define paths
    downloads_path = os.path.join(os.path.expanduser("~"), "Downloads")
    categories_path = os.path.join(downloads_path, "Images")
    
    # Create main Images folder if it doesn't exist
    if not os.path.exists(categories_path):
        os.makedirs(categories_path)
    
    # Create event handler
    event_handler = ImageOrganizerHandler(downloads_path, categories_path)
    
    # Create observer
    observer = Observer()
    observer.schedule(event_handler, downloads_path, recursive=False)
    
    # Start the observer
    observer.start()
    logger.info("Image organizer started. Monitoring Downloads folder...")
    
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        observer.stop()
        logger.info("Image organizer stopped by user")
    
    observer.join()

if __name__ == "__main__":
    main()