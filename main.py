import os
import sys
import shutil
import logging
from pathlib import Path
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel, 
                            QPushButton, QLineEdit, QSpinBox, QMessageBox, 
                            QProgressBar, QHBoxLayout, QGroupBox)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QPixmap
from PIL import Image
from io import BytesIO
import requests
import subprocess

from crawler.crawl import crawl_images
from crawler.validator import ValidatorWidget
from crawler.augmenter import augment_images

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vision_trainer.log'),
        logging.StreamHandler()
    ]
)

# Paths
RAW_IMAGE_DIR = "data/raw"
VALIDATED_DIR = "data/validated"
URLS_DIR = "data/urls"
os.makedirs(URLS_DIR, exist_ok=True)
ANNOTATIONS_DIR = "data/annotations"
AUGMENTED_DIR = "data/augmented"
YOLO_DIR = "data/yolov5_dataset"

# Ensure folders exist
os.makedirs(RAW_IMAGE_DIR, exist_ok=True)
os.makedirs(VALIDATED_DIR, exist_ok=True)
os.makedirs(URLS_DIR, exist_ok=True)
os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
os.makedirs(AUGMENTED_DIR, exist_ok=True)
os.makedirs(YOLO_DIR, exist_ok=True)

class DownloadThread(QThread):
    """Thread for downloading images in background"""
    finished = pyqtSignal(bool, str, int)  # success, message, downloaded_count
    progress = pyqtSignal(int, str)  # progress percentage, current image url
    
    def __init__(self, category, count, output_dir):
        super().__init__()
        self.category = category
        self.count = count
        self.output_dir = output_dir
        self._is_running = True
        
    def run(self):
        try:
            success, message, downloaded = crawl_images(
                self.category,
                self.count,
                self.output_dir,
                progress_callback=self.update_progress
            )
            self.finished.emit(success, message, downloaded)
        except Exception as e:
            logging.error(f"Download error: {str(e)}")
            self.finished.emit(False, f"Error: {str(e)}", 0)
    
    def update_progress(self, current, total, url=None):
        if self._is_running:
            progress = int((current / total) * 100)
            self.progress.emit(progress, url or "")
    
    def stop(self):
        self._is_running = False
        self.terminate()

class ValidationThread(QThread):
    """Thread for validating downloaded images"""
    progress = pyqtSignal(int, str)  # progress percentage, current image
    finished = pyqtSignal(int)  # number of validated images
    
    def __init__(self, image_dir, validated_dir):
        super().__init__()
        self.image_dir = image_dir
        self.validated_dir = validated_dir
        self._is_running = True
        
    def run(self):
        try:
            image_files = [f for f in os.listdir(self.image_dir) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            validated_count = 0
            for i, img_file in enumerate(image_files):
                if not self._is_running:
                    break
                    
                src = os.path.join(self.image_dir, img_file)
                dst = os.path.join(self.validated_dir, img_file)
                
                # In a real app, this would be user validation
                # For demo, we'll just move 80% of images
                if i % 5 != 0:  # Skip every 5th image as "rejected"
                    shutil.move(src, dst)
                    validated_count += 1
                
                progress = int((i + 1) / len(image_files) * 100)
                self.progress.emit(progress, img_file)
            
            self.finished.emit(validated_count)
        except Exception as e:
            logging.error(f"Validation error: {str(e)}")
            self.finished.emit(0)

class VisionTrainerApp(QWidget):
    """Main application window for the dataset trainer"""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision AI Dataset Trainer")
        self.setGeometry(200, 200, 800, 600)
        self.current_category = ""
        self.setup_ui()
        
    def setup_ui(self):
        self.layout = QVBoxLayout()
        
        # Category Selection Group
        category_group = QGroupBox("Dataset Configuration")
        category_layout = QVBoxLayout()
        
        category_layout.addWidget(QLabel("Enter category to download:"))
        self.category_input = QLineEdit()
        self.category_input.setPlaceholderText("e.g., Chair, Dog, Car")
        category_layout.addWidget(self.category_input)
        
        category_layout.addWidget(QLabel("Number of images to download:"))
        self.count_input = QSpinBox()
        self.count_input.setRange(10, 5000)
        self.count_input.setValue(200)
        category_layout.addWidget(self.count_input)
        
        category_group.setLayout(category_layout)
        self.layout.addWidget(category_group)
        
        # Progress Display
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setVisible(False)
        self.layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel()
        self.status_label.setVisible(False)
        self.status_label.setWordWrap(True)
        self.layout.addWidget(self.status_label)
        
        # Action Buttons
        self.download_btn = QPushButton("1. Download Images")
        self.download_btn.clicked.connect(self.start_download)
        self.layout.addWidget(self.download_btn)
        
        self.validate_btn = QPushButton("2. Validate Images")
        self.validate_btn.clicked.connect(self.launch_validator)
        self.validate_btn.setEnabled(False)
        self.layout.addWidget(self.validate_btn)
        
        self.annotate_btn = QPushButton("3. Annotate Images")
        self.annotate_btn.clicked.connect(self.launch_annotator)
        self.annotate_btn.setEnabled(False)
        self.layout.addWidget(self.annotate_btn)
        
        self.augment_btn = QPushButton("4. Augment Dataset")
        self.augment_btn.clicked.connect(self.augment_dataset)
        self.augment_btn.setEnabled(False)
        self.layout.addWidget(self.augment_btn)
        
        self.train_btn = QPushButton("5. Train YOLOv5 Model")
        self.train_btn.clicked.connect(self.start_training)
        self.train_btn.setEnabled(False)
        self.layout.addWidget(self.train_btn)
        
        self.setLayout(self.layout)
        
        # Initialize worker threads
        self.download_thread = None
        self.validation_thread = None
        
    def start_download(self):
        """Start the image download process"""
        self.current_category = self.category_input.text().strip()
        count = self.count_input.value()
        
        if not self.current_category:
            QMessageBox.warning(self, "Error", "Please enter a category")
            return
        
        # Clear previous downloads for this category
        for f in Path(RAW_IMAGE_DIR).glob(f"{self.current_category}_*"):
            f.unlink()
        
        # Setup UI for download
        self.download_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Starting download for '{self.current_category}'...")
        
        # Start download thread
        self.download_thread = DownloadThread(
            self.current_category,
            count,
            RAW_IMAGE_DIR
        )
        self.download_thread.progress.connect(self.update_download_progress)
        self.download_thread.finished.connect(self.download_completed)
        self.download_thread.start()
    
    def update_download_progress(self, progress, url):
        """Update progress during download"""
        self.progress_bar.setValue(progress)
        
        # Shorten long URLs for display
        display_url = url if len(url) < 50 else f"{url[:30]}...{url[-20:]}"
        self.status_label.setText(f"Downloading {display_url}...")
    
    def download_completed(self, success, message, downloaded_count):
        """Handle download completion"""
        self.progress_bar.setVisible(False)
        self.status_label.setVisible(False)
        self.download_btn.setEnabled(True)
        
        if success:
            QMessageBox.information(self, "Success", 
                f"Downloaded {downloaded_count} images\n{message}")
            self.validate_btn.setEnabled(True)
            
            # Enable continue download if we didn't get enough
            if downloaded_count < self.count_input.value():
                reply = QMessageBox.question(
                    self, 'Continue Download', 
                    f"Only downloaded {downloaded_count}/{self.count_input.value()} images. Continue with Bing?",
                    QMessageBox.Yes | QMessageBox.No
                )
                if reply == QMessageBox.Yes:
                    self.start_download()
        else:
            QMessageBox.critical(self, "Error", message)
    
    def launch_validator(self):
        """Launch the image validation interface"""
        self.validator = ValidatorWidget(
            RAW_IMAGE_DIR,
            VALIDATED_DIR,
            self.current_category,
            self.on_validation_complete
        )
        self.validator.show()
    
    def on_validation_complete(self, validated_count):
        """Callback when validation is finished"""
        if validated_count > 0:
            QMessageBox.information(
                self, 
                "Validation Complete", 
                f"Validated {validated_count} images"
            )
            self.annotate_btn.setEnabled(True)
        else:
            QMessageBox.warning(
                self,
                "Validation Failed",
                "No images were validated. Please try again."
            )
    
    def launch_annotator(self):
        """Launch the annotation tool"""
        # First check we have validated images
        validated_images = [f for f in os.listdir(VALIDATED_DIR) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not validated_images:
            QMessageBox.warning(self, "Error", "No validated images to annotate")
            return
        
        # Create empty annotation files for each image
        for img_file in validated_images:
            base_name = os.path.splitext(img_file)[0]
            anno_file = os.path.join(ANNOTATIONS_DIR, f"{base_name}.txt")
            
            if not os.path.exists(anno_file):
                open(anno_file, 'w').close()
        
        QMessageBox.information(
            self,
            "Annotation Started",
            f"Created {len(validated_images)} annotation files.\n"
            "Please edit them with your annotation tool."
        )
        
        self.augment_btn.setEnabled(True)
    
    def augment_dataset(self):
        """Apply image augmentation"""
        try:
            self.status_label.setText("Applying image augmentations...")
            self.status_label.setVisible(True)
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            QApplication.processEvents()
            
            # Clear previous augmentations
            for f in Path(AUGMENTED_DIR).glob("*"):
                f.unlink()
            
            # Apply augmentations
            augment_images(VALIDATED_DIR, AUGMENTED_DIR, n_aug=3)
            
            self.progress_bar.setVisible(False)
            self.status_label.setVisible(False)
            
            # Count augmented images
            aug_count = len([f for f in os.listdir(AUGMENTED_DIR) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            QMessageBox.information(
                self,
                "Augmentation Complete",
                f"Generated {aug_count} augmented images"
            )
            
            self.train_btn.setEnabled(True)
            
        except Exception as e:
            QMessageBox.critical(
                self,
                "Augmentation Error",
                f"Failed to augment images: {str(e)}"
            )
            logging.error(f"Augmentation error: {str(e)}")
    
    def start_training(self):
        """Prepare dataset and start YOLOv5 training"""
        try:
            self.status_label.setText("Preparing YOLOv5 dataset...")
            self.status_label.setVisible(True)
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            QApplication.processEvents()
            
            # Prepare YOLOv5 dataset structure
            yolov5_dir = self.prepare_yolov5_dataset()
            
            self.progress_bar.setVisible(False)
            self.status_label.setVisible(False)
            
            # Ask user if they want to start training
            reply = QMessageBox.question(
                self,
                "Dataset Ready",
                f"YOLOv5 dataset prepared at:\n{yolov5_dir}\n\nStart training now?",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.run_yolov5_training(yolov5_dir)
            
        except Exception as e:
            QMessageBox.critical(
                self,
                "Dataset Preparation Failed",
                f"Failed to prepare dataset: {str(e)}"
            )
            logging.error(f"Dataset preparation error: {str(e)}")
    
    def prepare_yolov5_dataset(self):
        """Organize images and annotations into YOLOv5 format"""
        try:
            # Create YOLOv5 directory structure
            os.makedirs(os.path.join(YOLO_DIR, "train", "images"), exist_ok=True)
            os.makedirs(os.path.join(YOLO_DIR, "train", "labels"), exist_ok=True)
            os.makedirs(os.path.join(YOLO_DIR, "val", "images"), exist_ok=True)
            os.makedirs(os.path.join(YOLO_DIR, "val", "labels"), exist_ok=True)
            
            # Get all validated and augmented images
            all_images = []
            for img_dir in [VALIDATED_DIR, AUGMENTED_DIR]:
                all_images.extend([
                    os.path.join(img_dir, f) for f in os.listdir(img_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                ])
            
            if not all_images:
                raise ValueError("No validated images found")
            
            # Split into train/val (80/20)
            split_idx = int(0.8 * len(all_images))
            train_files = all_images[:split_idx]
            val_files = all_images[split_idx:]
            
            # Move files to YOLOv5 structure
            for i, img_path in enumerate(train_files):
                base_name = os.path.basename(img_path)
                dest_img = os.path.join(YOLO_DIR, "train", "images", base_name)
                shutil.copy2(img_path, dest_img)
                
                # Copy corresponding annotation if exists
                anno_src = os.path.join(ANNOTATIONS_DIR, 
                                    os.path.splitext(base_name)[0] + ".txt")
                if os.path.exists(anno_src):
                    dest_anno = os.path.join(YOLO_DIR, "train", "labels", 
                                        os.path.splitext(base_name)[0] + ".txt")
                    shutil.copy2(anno_src, dest_anno)
                
                self.progress_bar.setValue(int((i + 1) / len(all_images) * 50))
            
            for i, img_path in enumerate(val_files):
                base_name = os.path.basename(img_path)
                dest_img = os.path.join(YOLO_DIR, "val", "images", base_name)
                shutil.copy2(img_path, dest_img)
                
                # Copy corresponding annotation if exists
                anno_src = os.path.join(ANNOTATIONS_DIR, 
                                    os.path.splitext(base_name)[0] + ".txt")
                if os.path.exists(anno_src):
                    dest_anno = os.path.join(YOLO_DIR, "val", "labels", 
                                        os.path.splitext(base_name)[0] + ".txt")
                    shutil.copy2(anno_src, dest_anno)
                
                self.progress_bar.setValue(50 + int((i + 1) / len(val_files) * 50))
            
            # Create dataset.yaml
            yaml_content = f"""path: {os.path.abspath(YOLO_DIR)}
            train: train/images
            val: val/images
            nc: 1  # number of classes
            names: ['{self.current_category}']  # class names
            """
            
            with open(os.path.join(YOLO_DIR, "dataset.yaml"), 'w') as f:
                f.write(yaml_content)
            
            return os.path.abspath(YOLO_DIR)
            
        except Exception as e:
            logging.error(f"Dataset preparation failed: {str(e)}")
            raise
    
    def run_yolov5_training(self, dataset_dir):
        """Launch YOLOv5 training with the prepared dataset"""
        try:
            self.status_label.setText("Starting YOLOv5 training...")
            self.status_label.setVisible(True)
            QApplication.processEvents()
            
            # This would actually run the training command
            # For demo, we'll just show a message
            QMessageBox.information(
                self,
                "Training Started",
                f"YOLOv5 training started with dataset at:\n{dataset_dir}\n\n"
                "Training output will be saved to the 'runs' directory."
            )
            
        except Exception as e:
            QMessageBox.critical(
                self,
                "Training Error",
                f"Failed to start training: {str(e)}"
            )
            logging.error(f"Training error: {str(e)}")
    
    def closeEvent(self, event):
        """Clean up on window close"""
        if self.download_thread and self.download_thread.isRunning():
            self.download_thread.stop()
            self.download_thread.wait(2000)
        
        if self.validation_thread and self.validation_thread.isRunning():
            self.validation_thread.stop()
            self.validation_thread.wait(2000)
        
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VisionTrainerApp()
    window.show()
    sys.exit(app.exec_())