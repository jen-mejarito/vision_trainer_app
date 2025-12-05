import csv
import requests
from fuzzywuzzy import fuzz
from fuzzywuzzy import process

class OpenImagesClassifier:
    def __init__(self):
        self.class_map = self._download_class_map()
        self.all_classes = list(self.class_map.keys())
        
    def _download_class_map(self):
        url = "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv"
        response = requests.get(url)
        return {
            description.lower(): class_id 
            for class_id, description in csv.reader(response.text.splitlines())
        }
    
    def find_best_match(self, user_input):
        """Finds the closest matching OpenImages class using fuzzy matching"""
        user_input = user_input.lower()
        
        # First try exact match
        if user_input in self.class_map:
            return self.class_map[user_input]
        
        # Then try fuzzy matching
        best_match, score = process.extractOne(
            user_input, 
            self.all_classes,
            scorer=fuzz.token_set_ratio
        )
        
        if score > 70:  # Only accept good matches
            return self.class_map[best_match]
        return None
    
    def get_class_id(self, category):
        """Debug class ID lookup"""
        print(f"Searching for category: {category}")
        print(f"Available categories sample: {list(self.class_map.items())[:10]}")
    # Rest of your existing method...
# Singleton instance
classifier = OpenImagesClassifier()