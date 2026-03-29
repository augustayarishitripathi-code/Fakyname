#!/usr/bin/env python3
"""
Comprehensive Backend API Testing for Fake News Detection App
Tests all endpoints: /api/predict, /api/model-info, /api/history
"""

import requests
import sys
import json
from datetime import datetime

class FakeNewsAPITester:
    def __init__(self, base_url="https://veracity-ai-3.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []

    def log_test(self, name, success, details=""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {name} - PASSED")
        else:
            print(f"❌ {name} - FAILED: {details}")
        
        self.test_results.append({
            "test": name,
            "success": success,
            "details": details
        })

    def test_model_info(self):
        """Test /api/model-info endpoint"""
        try:
            response = requests.get(f"{self.api_url}/model-info", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if data.get("status") == "loaded":
                    self.log_test("Model Info API", True, f"Model status: {data.get('status')}")
                    return True
                else:
                    self.log_test("Model Info API", False, f"Model not loaded: {data}")
                    return False
            else:
                self.log_test("Model Info API", False, f"HTTP {response.status_code}: {response.text}")
                return False
                
        except Exception as e:
            self.log_test("Model Info API", False, f"Exception: {str(e)}")
            return False

    def test_predict_fake_news(self):
        """Test /api/predict with fake news sample"""
        fake_news_text = "SHOCKING: Scientists discover that 5G towers are actually mind control devices installed by the government! Exposed documents reveal the truth they don't want you to know!"
        
        try:
            response = requests.post(
                f"{self.api_url}/predict",
                json={"text": fake_news_text},
                headers={"Content-Type": "application/json"},
                timeout=15
            )
            
            if response.status_code == 200:
                data = response.json()
                prediction = data.get("prediction")
                confidence = data.get("confidence")
                is_fake = data.get("is_fake")
                
                if prediction == "Fake" and is_fake == True:
                    self.log_test("Predict Fake News", True, f"Correctly identified as {prediction} with {confidence}% confidence")
                    return True
                else:
                    self.log_test("Predict Fake News", False, f"Expected 'Fake', got '{prediction}' (is_fake: {is_fake})")
                    return False
            else:
                self.log_test("Predict Fake News", False, f"HTTP {response.status_code}: {response.text}")
                return False
                
        except Exception as e:
            self.log_test("Predict Fake News", False, f"Exception: {str(e)}")
            return False

    def test_predict_real_news(self):
        """Test /api/predict with real news sample"""
        real_news_text = "The Federal Reserve announced a 0.25% interest rate increase today, citing concerns about inflation. Economic experts expect this to have moderate impacts on consumer lending rates."
        
        try:
            response = requests.post(
                f"{self.api_url}/predict",
                json={"text": real_news_text},
                headers={"Content-Type": "application/json"},
                timeout=15
            )
            
            if response.status_code == 200:
                data = response.json()
                prediction = data.get("prediction")
                confidence = data.get("confidence")
                is_fake = data.get("is_fake")
                
                if prediction == "Real" and is_fake == False:
                    self.log_test("Predict Real News", True, f"Correctly identified as {prediction} with {confidence}% confidence")
                    return True
                else:
                    self.log_test("Predict Real News", False, f"Expected 'Real', got '{prediction}' (is_fake: {is_fake})")
                    return False
            else:
                self.log_test("Predict Real News", False, f"HTTP {response.status_code}: {response.text}")
                return False
                
        except Exception as e:
            self.log_test("Predict Real News", False, f"Exception: {str(e)}")
            return False

    def test_predict_validation(self):
        """Test /api/predict input validation"""
        # Test empty text
        try:
            response = requests.post(
                f"{self.api_url}/predict",
                json={"text": ""},
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            if response.status_code == 400:
                self.log_test("Predict Validation (Empty)", True, "Correctly rejected empty text")
            else:
                self.log_test("Predict Validation (Empty)", False, f"Expected 400, got {response.status_code}")
                
        except Exception as e:
            self.log_test("Predict Validation (Empty)", False, f"Exception: {str(e)}")

        # Test short text
        try:
            response = requests.post(
                f"{self.api_url}/predict",
                json={"text": "short"},
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            if response.status_code == 400:
                self.log_test("Predict Validation (Short)", True, "Correctly rejected short text")
                return True
            else:
                self.log_test("Predict Validation (Short)", False, f"Expected 400, got {response.status_code}")
                return False
                
        except Exception as e:
            self.log_test("Predict Validation (Short)", False, f"Exception: {str(e)}")
            return False

    def test_history_endpoint(self):
        """Test /api/history endpoint"""
        try:
            response = requests.get(f"{self.api_url}/history", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, list):
                    self.log_test("History API", True, f"Retrieved {len(data)} history items")
                    return True
                else:
                    self.log_test("History API", False, f"Expected list, got {type(data)}")
                    return False
            else:
                self.log_test("History API", False, f"HTTP {response.status_code}: {response.text}")
                return False
                
        except Exception as e:
            self.log_test("History API", False, f"Exception: {str(e)}")
            return False

    def test_root_endpoint(self):
        """Test /api/ root endpoint"""
        try:
            response = requests.get(f"{self.api_url}/", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if "message" in data:
                    self.log_test("Root API", True, f"Message: {data['message']}")
                    return True
                else:
                    self.log_test("Root API", False, f"No message in response: {data}")
                    return False
            else:
                self.log_test("Root API", False, f"HTTP {response.status_code}: {response.text}")
                return False
                
        except Exception as e:
            self.log_test("Root API", False, f"Exception: {str(e)}")
            return False

    def run_all_tests(self):
        """Run all backend API tests"""
        print("🚀 Starting Fake News Detection API Tests")
        print(f"Testing against: {self.base_url}")
        print("=" * 60)
        
        # Test in logical order
        self.test_root_endpoint()
        self.test_model_info()
        self.test_predict_fake_news()
        self.test_predict_real_news()
        self.test_predict_validation()
        self.test_history_endpoint()
        
        print("\n" + "=" * 60)
        print(f"📊 Test Results: {self.tests_passed}/{self.tests_run} tests passed")
        
        if self.tests_passed == self.tests_run:
            print("🎉 All tests passed!")
            return 0
        else:
            print("⚠️  Some tests failed. Check the details above.")
            return 1

def main():
    tester = FakeNewsAPITester()
    return tester.run_all_tests()

if __name__ == "__main__":
    sys.exit(main())