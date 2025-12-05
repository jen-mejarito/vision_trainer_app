import requests
import concurrent.futures
from datetime import datetime
import os

def timed_request(url, timeout=10):
    """Make a timed HTTP request with error handling"""
    start = datetime.now()
    try:
        response = requests.head(url, timeout=timeout)
        return {
            'url': url,
            'status': response.status_code,
            'time_ms': (datetime.now() - start).total_seconds() * 1000,
            'error': None
        }
    except Exception as e:
        return {
            'url': url,
            'status': None,
            'time_ms': (datetime.now() - start).total_seconds() * 1000,
            'error': str(e)
        }

def test_connectivity():
    """Test all critical endpoints in parallel"""
    endpoints = [
        # Metadata endpoints
        "https://storage.googleapis.com/openimages/v6/oidv6-class-descriptions.csv",
        "https://api.openimages.org/api/v1/images?label_ids=/m/01mzpv&page_size=1",
        
        # Sample images from different domains
        "https://openimages-dataset.s3.amazonaws.com/train/000002b66c9c498e.jpg",
        "https://openimages-datasets.s3.amazonaws.com/train/000002b66c9c498e.jpg",
        "https://openimages-dataset.s3.amazonaws.com/validation/000002b66c9c498e.jpg"
    ]

    print("=== Running Parallel Connection Tests ===")
    with concurrent.futures.ThreadPoolExecutor() as executor:
        results = list(executor.map(timed_request, endpoints))

    for result in results:
        print(f"{result['url']}")
        print(f"Status: {result['status']} | Time: {result['time_ms']:.0f}ms")
        if result['error']:
            print(f"ERROR: {result['error']}")
        print()

def quick_class_test(category="chair"):
    """Quick test for class ID lookup"""
    print("\n=== Quick Class Test ===")
    url = "https://storage.googleapis.com/openimages/v6/oidv6-class-descriptions.csv"
    
    start = datetime.now()
    try:
        response = requests.get(url, timeout=5)
        for line in response.text.splitlines():
            if category.lower() in line.lower():
                class_id, desc = line.split(",", 1)
                print(f"Found: {desc.strip()} (ID: {class_id})")
                print(f"Time: {(datetime.now() - start).total_seconds() * 1000:.0f}ms")
                return class_id
        print("Class not found")
    except Exception as e:
        print(f"Error: {str(e)}")
    return None

def test_image_download(class_id, quick=True):
    """Test actual image downloads with timeout"""
    print("\n=== Image Download Test ===")
    test_urls = [
        f"https://openimages-dataset.s3.amazonaws.com/train/{class_id[:3]}.jpg",
        f"https://openimages-datasets.s3.amazonaws.com/train/{class_id[:3]}.jpg",
        "https://openimages-dataset.s3.amazonaws.com/train/000002b66c9c498e.jpg"
    ]

    if not quick:
        # Get real URLs from API if not in quick mode
        api_url = f"https://api.openimages.org/api/v1/images?label_ids={class_id}&page_size=3"
        try:
            response = requests.get(api_url, timeout=5)
            test_urls = [img['url'] for img in response.json().get('images', [])[:3]]
        except:
            pass

    successes = 0
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(timed_request, url, 5): url for url in test_urls}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            print(f"{result['url']} - {result['status']} ({result['time_ms']:.0f}ms)")
            if result['status'] == 200:
                successes += 1

    print(f"\nSuccess rate: {successes}/{len(test_urls)}")
    return successes > 0

if __name__ == "__main__":
    # Run all tests
    test_connectivity()
    class_id = quick_class_test()
    
    if class_id:
        test_image_download(class_id, quick=True)
    
    print("\nTip: If downloads fail, try these alternative domains:")
    print("1. s3.amazonaws.com/openimages-dataset")
    print("2. storage.googleapis.com/openimages")
    print("3. api.openimages.org for official API access")