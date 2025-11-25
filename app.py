"""
SkillForge AI - Complete Flask Backend
Features: Firebase Auth, AI Interview (Gemini), Speech Recognition, 
Resume Analysis, Job Scraping, AI Quiz
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
from datetime import datetime
import json 
import smtplib
from email.message import EmailMessage

# Firebase Admin
import firebase_admin
from firebase_admin import credentials, auth, firestore, storage
from google.api_core.exceptions import NotFound as GcpNotFound
from google.cloud.firestore_v1 import FieldFilter
from google.cloud import storage as google_storage

# Gemini AI
import google.generativeai as genai

# Speech Recognition
import speech_recognition as sr
from pydub import AudioSegment
from pydub.utils import which as pydub_which
import io

# Text to Speech
from gtts import gTTS
import base64

# Resume Analysis
import PyPDF2
import docx2txt
import ast

# Web Scraping
from bs4 import BeautifulSoup
import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# Utilities
import tempfile
import traceback
from functools import wraps
import uuid
from werkzeug.utils import secure_filename
import re
from urllib.parse import urlparse, parse_qs, unquote, urljoin
import shutil
import subprocess

# ============================================================================
# CONFIGURATION
# ============================================================================

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

def create_safe_response(success=True, data=None, error=None, code=200):
    """Create a standardized API response"""
    response = {
        'success': success,
        'timestamp': datetime.utcnow().isoformat()
    }
    
    if data is not None:
        response['data'] = data
    if error is not None:
        response['error'] = error
        
    return jsonify(response), code

@app.after_request
def after_request(response):
    """Ensure proper CORS headers on all responses"""
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@app.route('/api/test/gemini', methods=['GET'])
def test_gemini():
    """Debug endpoint to test Gemini API connection"""
    try:
        return jsonify({
            'api_key_set': bool(GEMINI_API_KEY),
            'api_key_length': len(GEMINI_API_KEY) if GEMINI_API_KEY else 0,
            'api_key_preview': GEMINI_API_KEY[:10] + '...' if GEMINI_API_KEY else None,
            'models_available': [str(m.name) for m in genai.list_models()]
        })
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

# Environment Variables (Set these in Google Cloud or .env file)
FIREBASE_CRED_PATH = os.getenv('FIREBASE_CRED_PATH', 'firebase-credentials.json')
# NOTE: Replace the placeholder below with your actual, valid Gemini API Key!
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')  # Default provided for testing
FIREBASE_CREDS_BASE64 = os.getenv('FIREBASE_CREDS_BASE64')

# Email/SMTP configuration
SUPPORT_EMAIL = os.getenv('SUPPORT_EMAIL', 'skillforgeai.ai@gmail.com')
SMTP_HOST = os.getenv('SMTP_HOST')
SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
SMTP_USER = os.getenv('SMTP_USER')
SMTP_PASS = os.getenv('SMTP_PASS')
SMTP_USE_TLS = os.getenv('SMTP_USE_TLS', 'true').strip().lower() in ('1', 'true', 'yes', 'y')
SMTP_FROM = os.getenv('SMTP_FROM')  # Defaults to SMTP_USER if not set

# Initialize Firebase Admin
try:
    creds_dict = None
    
    if FIREBASE_CREDS_BASE64:
        # Load credentials from base64 string
        try:
            creds_json = base64.b64decode(FIREBASE_CREDS_BASE64).decode('utf-8')
            creds_dict = json.loads(creds_json)
        except Exception as base64_error:
            print(f"Failed to decode base64 credentials: {base64_error}")
    
    if not creds_dict and os.path.exists(FIREBASE_CRED_PATH):
        # Load credentials from file path
        try:
            with open(FIREBASE_CRED_PATH, 'r') as f:
                creds_dict = json.load(f)
        except Exception as file_error:
            print(f"Failed to load credentials file: {file_error}")
    
    if not creds_dict:
        raise ValueError("No valid credentials found")
        
    cred = credentials.Certificate(creds_dict)
    firebase_admin.initialize_app(cred, {
        'storageBucket': f"{creds_dict['project_id']}.appspot.com"
    })
    
    db = firestore.client()
    bucket = storage.bucket()
    print(f"✓ Firebase initialized successfully for project: {creds_dict['project_id']}")
except Exception as e:
    print(f"⚠ Firebase initialization failed: {e}")
    print("Please set FIREBASE_CREDS_BASE64 or ensure firebase-credentials.json exists.")
    db = None
    bucket = None

# Initialize Gemini AI
try:
    if not GEMINI_API_KEY or len(GEMINI_API_KEY) < 20:  # Basic validation
        raise ValueError("Invalid API key format")
        
    print(f"Configuring Gemini AI with API key: {GEMINI_API_KEY[:10]}...")
    
    # Configure with safety settings
    genai.configure(
        api_key=GEMINI_API_KEY,
        transport='rest'  # Force REST transport instead of gRPC
    )
    
    # List available models
    print("Fetching available models...")
    models = genai.list_models()
    for model in models:
        # print(f"Found model: {model.name}") # Commented out for cleaner output
        pass
    
    # Select the highest-quota model for the free tier
    model_name = 'models/gemini-2.5-flash' 
    print(f"Initializing Gemini model: {model_name}")
    
    # Configure the model with safety settings
    generation_config = {
        'temperature': 0.7,
        'top_p': 0.8,
        'top_k': 40,
        'max_output_tokens': 4096, # Increased token limit for full response
    }
    
    safety_settings = [
        {
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_HATE_SPEECH",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        }
    ]
    
    gemini_model = genai.GenerativeModel(
        model_name=model_name,
        generation_config=generation_config,
        safety_settings=safety_settings
    )
    
    # Test with a simple prompt
    print("Testing Gemini model with a simple prompt...")
    try:
        # Use the configured gemini_model (flash-lite) for testing
        test_response = gemini_model.generate_content(
            "Hello",
            generation_config={
                'temperature': 0.1,
                'max_output_tokens': 50,
                'top_k': 1,
                'top_p': 0.1,
            },
            safety_settings=safety_settings
        )
        print(f"Test response received: {test_response.text if test_response else 'None'}")
        
        # NOTE: Removed the old logic that switched to the 'flash' model.
        
    except Exception as test_e:
        print(f"Test generation error: {test_e}")
        raise
        
    print(f"✓ Gemini AI initialized and tested successfully using {model_name}")
except Exception as e:
    print("\n⚠ Gemini AI initialization failed!")
    print(f"Error details: {str(e)}")
    print("\nTroubleshooting steps:")
    print("1. Check if GEMINI_API_KEY is set correctly")
    print("2. Verify the API key format and length")
    print("3. Ensure the API key has proper permissions")
    print("4. Check network connectivity to Gemini services")
    gemini_model = None

# ============================================================================
# AUTHENTICATION MIDDLEWARE
# ============================================================================

def parse_auth_header(auth_header):
    """Parse and validate the Authorization header format"""
    if not auth_header:
        return None, "No Authorization header"
        
    parts = auth_header.split()
    if len(parts) != 2:
        return None, "Invalid Authorization format. Use: Bearer <token>"
        
    if parts[0].lower() != 'bearer':
        return None, "Authorization must start with 'Bearer'"
        
    token = parts[1].strip()
    if not token:
        return None, "Empty token"
        
    # Basic token format validation
    if len(token) < 20:  # Firebase tokens are much longer
        return None, "Token too short to be valid"
        
    # Check for common token format issues
    if '.' not in token:  # JWT tokens contain at least one dot
        return None, "Invalid token format"
        
    return token, None


def require_auth(f):
    """Decorator to require Firebase authentication"""
    @wraps(f)
    def decorated(*args, **kwargs):
        print("\n=== Authentication Check ===")
        print(f"Request path: {request.path}")
        print(f"Request method: {request.method}")
        # print("Request headers:") # Commented out for cleaner output
        
        # Check Firebase initialization
        if db is None:
            print("⚠ Firebase not initialized")
            return jsonify({
                'error': 'Firebase authentication not available. Please check server configuration.',
                'code': 'FIREBASE_NOT_INITIALIZED'
            }), 503

        # Get and validate Authorization header
        auth_header = request.headers.get('Authorization', '')
        if not auth_header:
            print("⚠ No Authorization header found")
            return jsonify({
                'error': 'No authentication token provided. Please login again.',
                'code': 'NO_TOKEN',
                'requiresLogin': True
            }), 401
            
        auth_header = auth_header.strip()
        print(f"Raw Authorization header length: {len(auth_header)}")
        print(f"Header starts with: {auth_header[:30]}...")
        
        # Parse and validate header format
        token, error = parse_auth_header(auth_header)
        if error:
            print(f"⚠ Auth header validation failed: {error}")
            return jsonify({
                'error': error,
                'code': 'INVALID_AUTH_HEADER'
            }), 401

        # Extract and verify token
        try:
            print(f"Verifying token with Firebase...")
            # Add clock tolerance for time synchronization issues
            decoded_token = auth.verify_id_token(token, clock_skew_seconds=10)
            
            if not decoded_token or 'uid' not in decoded_token:
                raise ValueError("Invalid token data")
                
            request.user_id = decoded_token['uid']
            print(f"✓ Token verified successfully")
            print(f"User ID: {decoded_token['uid']}")
            
            # Add token info to request for debugging
            request.token_info = {
                'issuer': decoded_token.get('iss'),
                'expires': decoded_token.get('exp'),
                'issued_at': decoded_token.get('iat')
            }
            
            return f(*args, **kwargs)
            
        except auth.InvalidIdTokenError as e:
            print(f"⚠ Invalid token: {e}")
            return jsonify({
                'error': 'Invalid authentication token',
                'code': 'INVALID_TOKEN',
                'details': str(e)
            }), 401
            
        except auth.ExpiredIdTokenError:
            print("⚠ Token has expired")
            return jsonify({
                'error': 'Your session has expired. Please refresh the page or login again.',
                'code': 'TOKEN_EXPIRED',
                'requiresRefresh': True
            }), 401
            
        except auth.RevokedIdTokenError:
            print("⚠ Token has been revoked")
            return jsonify({
                'error': 'Token has been revoked',
                'code': 'TOKEN_REVOKED'
            }), 401
            
        except Exception as e:
            print(f"⚠ Token verification failed: {str(e)}")
            return jsonify({
                'error': 'Token verification failed',
                'code': 'TOKEN_VERIFICATION_FAILED',
                'details': str(e)
            }), 401
            
    return decorated

# ============================================================================
# FILE UPLOAD CONFIGURATION
# ============================================================================

# File upload settings
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max file size
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'uploads')
app.config['RESUME_FOLDER'] = os.path.join(app.config['UPLOAD_FOLDER'], 'resumes')
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'docx'}

# ============================================================================
# FFMPEG/PYDUB CONFIGURATION HELPERS
# ============================================================================

def ensure_ffmpeg_configured():
    """Best-effort to locate ffmpeg/ffprobe and configure pydub.
    Returns a dict with paths and status for diagnostics.
    """
    info = {
        'ffmpeg_in_path': False,
        'ffprobe_in_path': False,
        'ffmpeg_path': None,
        'ffprobe_path': None,
        'configured': False,
    }

    # Try system PATH first
    ffmpeg_path = pydub_which('ffmpeg') or shutil.which('ffmpeg')
    ffprobe_path = pydub_which('ffprobe') or shutil.which('ffprobe')

    # Try common Windows install locations
    if os.name == 'nt':
        candidates = [
            r"C:\\ffmpeg\\bin",
            r"C:\\Program Files\\ffmpeg\\bin",
            r"C:\\Program Files (x86)\\ffmpeg\\bin",
            r"C:\\Tools\\ffmpeg\\bin",
        ]
        for base in candidates:
            try:
                ff = os.path.join(base, 'ffmpeg.exe')
                fp = os.path.join(base, 'ffprobe.exe')
                if not ffmpeg_path and os.path.exists(ff):
                    ffmpeg_path = ff
                if not ffprobe_path and os.path.exists(fp):
                    ffprobe_path = fp
            except Exception:
                pass

    # If found, set pydub configuration
    if ffmpeg_path:
        AudioSegment.converter = ffmpeg_path
        info['ffmpeg_in_path'] = True
        info['ffmpeg_path'] = ffmpeg_path
    if ffprobe_path:
        AudioSegment.ffprobe = ffprobe_path
        info['ffprobe_in_path'] = True
        info['ffprobe_path'] = ffprobe_path

    info['configured'] = bool(ffmpeg_path)
    if info['configured']:
        print(f"✓ ffmpeg configured at: {ffmpeg_path}")
        if ffprobe_path:
            print(f"✓ ffprobe configured at: {ffprobe_path}")
    else:
        print("⚠ ffmpeg not found on PATH. Audio conversion may fail. Please install ffmpeg and ensure it's in PATH.")

    return info

# Configure ffmpeg for pydub at startup
FFMPEG_INFO = ensure_ffmpeg_configured()

# ============================================================================
# AUTHENTICATION ENDPOINTS
# ============================================================================

@app.route('/api/auth/signup', methods=['POST'])
def signup():
    """Create new user account"""
    if db is None:
        return jsonify({'error': 'Firebase backend not available. Cannot sign up.'}), 503
    try:
        data = request.json
        email = data.get('email')
        password = data.get('password')
        name = data.get('name')
        username = data.get('username')
        
        if not all([email, password, name, username]):
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Create user in Firebase
        user = auth.create_user(
            email=email,
            password=password,
            display_name=name
        )
        
        # Store additional user data in Firestore
        db.collection('users').document(user.uid).set({
            'username': username,
            'name': name,
            'email': email,
            'created_at': firestore.SERVER_TIMESTAMP,
            'membership': 'free'
        })
        
        return jsonify({
            'success': True,
            'user_id': user.uid,
            'message': 'Account created successfully'
        }), 201
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/auth/login', methods=['POST'])
def login():
    """Login endpoint (Frontend handles Firebase auth, this is for additional logic)"""
    # This endpoint is mostly for side-effects like updating last login time.
    # The frontend is responsible for the actual Firebase login.
    try:
        data = request.json
        uid = data.get('uid')
        
        if db and uid:
            # Update last login
            db.collection('users').document(uid).update({
                'last_login': firestore.SERVER_TIMESTAMP
            })
        
        return jsonify({'success': True, 'message': 'Login successful'}), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ============================================================================
# USER PROFILE ENDPOINTS
# ============================================================================

@app.route('/api/users/me', methods=['GET'])
@require_auth
def get_my_profile():
    """Return the current user's profile stored in Firestore"""
    if db is None:
        return jsonify({'error': 'Firebase backend not available'}), 503
    try:
        doc_ref = db.collection('users').document(request.user_id)
        doc = doc_ref.get()
        if not doc.exists:
            return jsonify({'error': 'Profile not found'}), 404

        profile = doc.to_dict() or {}
        profile.update({'uid': request.user_id})
        return jsonify({'profile': profile}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/users/me', methods=['PUT', 'PATCH'])
@require_auth
def update_my_profile():
    """Update allowed profile fields for the current user"""
    if db is None:
        return jsonify({'error': 'Firebase backend not available'}), 503

    try:
        payload = request.get_json(silent=True) or {}
        try:
            print(f"[PROFILE UPDATE] user={request.user_id} payload_keys={list(payload.keys())}")
        except Exception:
            pass

        # Whitelist of fields allowed to be updated from client
        allowed_fields = {
            'name', 'username', 'phone', 'bio', 'headline', 'location',
            'skills', 'links', 'experience', 'education', 'avatarUrl'
        }

        update_data = {}
        for key, value in payload.items():
            if key in allowed_fields:
                # Basic normalization for common fields
                if key == 'skills' and isinstance(value, list):
                    # Ensure a short list of strings
                    update_data[key] = [str(s)[:50] for s in value][:50]
                elif key in {'experience', 'education'} and isinstance(value, list):
                    # Store as-is (expects list of objects)
                    update_data[key] = value[:50]
                elif key == 'links' and isinstance(value, dict):
                    # Keep a small set of links
                    sanitized = {}
                    for lk, lv in list(value.items())[:10]:
                        sanitized[str(lk)[:20]] = str(lv)[:200]
                    update_data[key] = sanitized
                else:
                    update_data[key] = value

        # If username is being updated, ensure uniqueness (best-effort)
        new_username = payload.get('username')
        if isinstance(new_username, str):
            new_username = new_username.strip()
        if new_username:
            try:
                # Only check if it's different than current
                current_doc = db.collection('users').document(request.user_id).get()
                current_username = (current_doc.to_dict() or {}).get('username') if current_doc.exists else None
                if not current_username or current_username != new_username:
                    q = db.collection('users').where('username', '==', new_username).limit(1)
                    snap = q.get()
                    taken = any(doc.id != request.user_id for doc in snap)
                    if taken:
                        return jsonify({'error': 'USERNAME_TAKEN'}), 409
            except Exception:
                # On failure of uniqueness check, proceed (client also checks)
                pass
            update_data['username'] = new_username

        if not update_data:
            return jsonify({'error': 'No allowed fields to update'}), 400

        update_data['updated_at'] = firestore.SERVER_TIMESTAMP

        doc_ref = db.collection('users').document(request.user_id)
        # Ensure the document exists (merge=True will create if missing)
        try:
            print(f"[PROFILE UPDATE] update_data_keys={list(update_data.keys())}")
        except Exception:
            pass
        doc_ref.set(update_data, merge=True)

        # Return the latest document
        new_doc = doc_ref.get()
        profile = new_doc.to_dict() or {}
        profile.update({'uid': request.user_id})
        return jsonify({'profile': profile, 'updated': True}), 200
    except Exception as e:
        print(f"[PROFILE UPDATE][ERROR] {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/users/bootstrap', methods=['POST'])
@require_auth
def bootstrap_my_profile():
    """Idempotently create/merge a minimal profile document for the current user.
    Use this right after client-side signup to ensure Firestore profile exists even if client writes fail due to rules/network.
    """
    if db is None:
        return jsonify({'error': 'Firebase backend not available'}), 503
    try:
        payload = request.get_json(silent=True) or {}
        username = str(payload.get('username') or '').strip()
        name = str(payload.get('name') or '').strip()
        email = str(payload.get('email') or '').strip()

        if not email:
            # Try to retrieve from Auth user record
            try:
                urec = auth.get_user(request.user_id)
                email = urec.email or ''
                if not name:
                    name = (urec.display_name or '').strip()
            except Exception:
                pass

        if not (username or name or email):
            return jsonify({'error': 'No profile fields provided'}), 400

        # Optional username uniqueness enforcement (best-effort)
        if username:
            try:
                q = db.collection('users').where('username', '==', username).limit(1)
                snap = q.get()
                taken = any(doc.id != request.user_id for doc in snap)
                if taken:
                    return jsonify({'error': 'USERNAME_TAKEN'}), 409
            except Exception:
                # Ignore failures and continue with merge
                pass

        data = {
            'updated_at': firestore.SERVER_TIMESTAMP,
        }
        if username:
            data['username'] = username
        if name:
            data['name'] = name
        if email:
            data['email'] = email
        # Ensure created_at if doc doesn't exist
        doc_ref = db.collection('users').document(request.user_id)
        if not doc_ref.get().exists:
            data['created_at'] = firestore.SERVER_TIMESTAMP
            data.setdefault('membership', 'free')

        doc_ref.set(data, merge=True)
        profile = doc_ref.get().to_dict() or {}
        profile['uid'] = request.user_id
        return jsonify({'profile': profile, 'bootstrapped': True}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================================================
# TOKEN REFRESH ENDPOINT
# ============================================================================

@app.route('/api/auth/refresh', methods=['POST'])
def refresh_token():
    """Refresh the Firebase auth token"""
    try:
        auth_header = request.headers.get('Authorization', '')
        if not auth_header:
            return jsonify({'error': 'No token provided'}), 401
            
        token, error = parse_auth_header(auth_header)
        if error:
            return jsonify({'error': error}), 401
            
        # Verify the existing token
        try:
            decoded_token = auth.verify_id_token(token, check_revoked=True)
            user_id = decoded_token['uid']
            
            # Create a custom token for the frontend to refresh
            custom_token = auth.create_custom_token(user_id)
            
            return jsonify({
                'token': custom_token.decode('utf-8'),
                'user_id': user_id
            })
            
        except (auth.ExpiredIdTokenError, auth.RevokedIdTokenError):
            return jsonify({
                'error': 'Token expired or revoked',
                'code': 'REQUIRES_RELOGIN'
            }), 401
            
        except Exception as e:
            return jsonify({'error': str(e)}), 401
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================================================
# AI INTERVIEW ENDPOINTS
# ============================================================================

@app.route('/api/interview/generate-questions', methods=['POST'])
@require_auth
def generate_interview_questions():
    """Generate interview questions based on role using Gemini"""
    try:
        data = request.json
        role = data.get('role', 'Software Engineer')
        difficulty = (data.get('difficulty', 'medium') or 'medium').lower()
        # Normalize difficulty synonyms
        if difficulty in ('beginner', 'easy'):
            difficulty = 'easy'
        elif difficulty in ('advanced', 'hard'):
            difficulty = 'hard'
        else:
            difficulty = 'medium'
        num_questions = data.get('num_questions', 5)
        category = (data.get('category') or '').strip()
        topic = (data.get('topic') or '').strip()
        
        if gemini_model is None:
            return jsonify({'error': 'Gemini AI not configured'}), 503
        
        scope_lines = []
        if category:
            scope_lines.append(f"Category: {category}")
        if topic:
            scope_lines.append(f"Topic focus: {topic}")
        scope_hint = ("\n" + "\n".join(scope_lines)) if scope_lines else ""

        prompt = f"""
Generate {num_questions} specific, realistic interview questions for a {role} position.
Difficulty: {difficulty}.{scope_hint}

Constraints:
- Make the questions tightly aligned to the given category/topic when provided.
- Each question should be answerable verbally in about 60 seconds.
- Include a balanced mix (as applicable): technical, behavioral (use STAR), problem-solving/design.

Return ONLY JSON (no prose) as an array with objects:
[
    {{
        "id": 1,
        "question": "...",
        "type": "technical" | "behavioral" | "problem-solving" | "design",
        "expected_points": ["key point 1", "key point 2"]
    }}
]
"""
        
        response = gemini_model.generate_content(prompt)
        questions_text = response.text.strip()
        
        # Extract JSON from markdown code blocks if present
        if "```json" in questions_text:
            questions_text = questions_text.split("```json")[1].split("```")[0].strip()
        elif "```" in questions_text:
            questions_text = questions_text.split("```")[1].split("```")[0].strip()
        
        # Robust parse with light cleanup
        try:
            questions = json.loads(questions_text)
        except Exception:
            # Try stripping trailing commas and normalizing quotes
            cleaned = re.sub(r",\s*([}\]])", r"\1", questions_text)
            try:
                questions = json.loads(cleaned)
            except Exception:
                # As a last resort, wrap into array if single object
                if questions_text.strip().startswith('{') and questions_text.strip().endswith('}'):
                    questions = [json.loads(cleaned)]
                else:
                    raise
        
        return jsonify({
            'success': True,
            'questions': questions,
            'role': role
        }), 200
        
    except Exception as e:
        print(f"Error generating questions: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/interview/evaluate-answer', methods=['POST'])
@require_auth
def evaluate_answer():
    """Evaluate interview answer using Gemini AI"""
    try:
        data = request.json
        question = data.get('question')
        answer = data.get('answer')
        question_type = data.get('type', 'technical')
        
        if gemini_model is None:
            return jsonify({'error': 'Gemini AI not configured'}), 503
        
        prompt = f"""You are an expert interviewer. Evaluate this interview answer.

Question: {question}
Question Type: {question_type}
Candidate's Answer: {answer}

Provide evaluation in JSON format:
{{
    "accuracy": 85,  # 0-100 score for correctness
    "confidence": 75,  # 0-100 score for confidence/clarity
    "score": 80,  # 0-100 overall score
    "strengths": ["clear communication", "good examples"],
    "improvements": ["could add more technical depth"],
    "feedback": "Overall good answer with room for improvement..."
}}
"""
        
        response = gemini_model.generate_content(prompt)
        evaluation_text = response.text.strip()
        
        # Extract JSON
        if "```json" in evaluation_text:
            evaluation_text = evaluation_text.split("```json")[1].split("```")[0].strip()
        elif "```" in evaluation_text:
            evaluation_text = evaluation_text.split("```")[1].split("```")[0].strip()
        
        evaluation = json.loads(evaluation_text)
        
        # Save evaluation to Firestore
        if db:
            db.collection('users').document(request.user_id).collection('evaluations').add({
                'question': question,
                'answer': answer,
                'evaluation': evaluation,
                'timestamp': firestore.SERVER_TIMESTAMP
            })
        
        return jsonify({
            'success': True,
            'evaluation': evaluation
        }), 200
        
    except Exception as e:
        print(f"Error evaluating answer: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# SPEECH RECOGNITION ENDPOINTS
# ============================================================================

@app.route('/api/speech/recognize', methods=['POST'])
@require_auth
def recognize_speech():
    """Convert speech audio to text"""
    # ========================================================================
    # DEVELOPER NOTE (From Gemini):
    # This function requires the 'ffmpeg' or 'libav' library to be installed
    # on the server to handle audio format conversions (e.g., webm to wav).
    #
    # If voice recording recognition is failing, this is the most likely cause.
    #
    # To fix this (on a server you control):
    # 1. Install ffmpeg (e.g., `sudo apt-get install ffmpeg` on Debian/Ubuntu)
    # 2. Ensure it's in the server's PATH.
    # 3. Restart this Python application.
    # ========================================================================
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']
        if not audio_file:
            return jsonify({'error': 'No audio stream received'}), 400

        # Determine original extension from filename or mimetype
        original_name = secure_filename(audio_file.filename or '')
        _, ext = os.path.splitext(original_name)
        ext = (ext or '').lower()
        if not ext:
            mt = (audio_file.mimetype or '').lower()
            if 'webm' in mt:
                ext = '.webm'
            elif 'ogg' in mt:
                ext = '.ogg'
            elif 'mpeg' in mt or 'mp3' in mt:
                ext = '.mp3'
            elif 'wav' in mt:
                ext = '.wav'
            else:
                # default to webm for MediaRecorder
                ext = '.webm'

        # Save uploaded bytes preserving extension
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            audio_file.save(tmp.name)
            src_path = tmp.name

        # Convert to WAV (PCM) using pydub/ffmpeg for speech_recognition
        wav_path = None
        try:
            fmt = ext.lstrip('.')
            audio_seg = AudioSegment.from_file(src_path, format=fmt if fmt else None)
            wav_path = src_path + '.__converted__.wav'
            audio_seg.export(wav_path, format='wav')
        except Exception as convert_e:
            print(f"Audio conversion failed: {convert_e}")
            # If conversion fails, attempt to continue only if already WAV
            if ext == '.wav':
                wav_path = src_path
            else:
                # Provide actionable error with ffmpeg diagnostics
                resp = {
                    'error': 'Audio conversion failed',
                    'details': str(convert_e),
                    'ffmpeg': {
                        'configured': FFMPEG_INFO.get('configured'),
                        'ffmpeg_path': FFMPEG_INFO.get('ffmpeg_path'),
                        'ffprobe_path': FFMPEG_INFO.get('ffprobe_path'),
                    }
                }
                try:
                    out = subprocess.run([FFMPEG_INFO.get('ffmpeg_path') or 'ffmpeg', '-version'], capture_output=True, text=True, timeout=3)
                    resp['ffmpeg']['version'] = out.stdout.splitlines()[0] if out.stdout else out.stderr.splitlines()[0] if out.stderr else ''
                except Exception as _:
                    pass
                # Cleanup
                try:
                    if os.path.exists(src_path):
                        os.remove(src_path)
                except Exception:
                    pass
                return jsonify(resp), 500

        # Recognize speech from WAV
        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(wav_path) as source:
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data)
        finally:
            # Cleanup temp files
            try:
                if os.path.exists(src_path) and src_path != wav_path:
                    os.remove(src_path)
            except Exception:
                pass
            try:
                if wav_path and os.path.exists(wav_path) and not wav_path.endswith(ext):
                    os.remove(wav_path)
            except Exception:
                pass

        return jsonify({'success': True, 'text': text}), 200
        
    except sr.UnknownValueError:
        return jsonify({'error': 'Could not understand audio'}), 400
    except Exception as e:
        print(f"Speech recognition error: {traceback.format_exc()}")
        return jsonify({
            'error': 'Speech recognition failed',
            'details': str(e),
            'ffmpeg': {
                'configured': FFMPEG_INFO.get('configured'),
                'ffmpeg_path': FFMPEG_INFO.get('ffmpeg_path'),
                'ffprobe_path': FFMPEG_INFO.get('ffprobe_path'),
            }
        }), 500

# ============================================================================
# INTERVIEW RESULTS STORAGE ENDPOINTS
# ============================================================================

@app.route('/api/interview/save-result', methods=['POST'])
@require_auth
def save_interview_result():
    """Persist an interview result summary for the authenticated user"""
    try:
        if not db:
            return jsonify({'error': 'Database not initialized'}), 503

        data = request.json or {}
        # Expected fields
        summary = {
            'role': data.get('role', 'Unknown'),
            'duration': int(data.get('duration', 0)),
            'num_questions': int(data.get('num_questions', 0)),
            'accuracy': float(data.get('accuracy', 0)),
            'confidence': float(data.get('confidence', 0)),
            'score': float(data.get('score', 0)),
            'details': data.get('details', []),  # optional per-question evaluations
            'timestamp': firestore.SERVER_TIMESTAMP,
            'userId': request.user_id,
        }

        try:
            doc_ref = db.collection('interview_results').add(summary)
            return jsonify({'success': True, 'id': doc_ref[1].id}), 201
        except GcpNotFound as nf:
            # Firestore database not initialized for the project –
            # don't fail UX; let the client keep local results.
            print("Firestore DB not found while saving interview result – returning soft success.")
            return jsonify({
                'success': True,
                'id': None,
                'warning': 'FIRESTORE_DB_NOT_FOUND',
                'message': 'Cloud Firestore is not initialized for this project; result kept locally.'
            }), 200

    except Exception as e:
        print(f"Save interview result error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/interview/results', methods=['GET'])
@require_auth
def list_interview_results():
    """List recent interview results for current user"""
    try:
        if not db:
            return jsonify({'error': 'Database not initialized'}), 503
        limit = int(request.args.get('limit', 10))
        query = (db.collection('interview_results')
                   .where(filter=FieldFilter('userId', '==', request.user_id))
                   .order_by('timestamp', direction=firestore.Query.DESCENDING)
                   .limit(limit))

        results = []
        for doc in query.stream():
            d = doc.to_dict()
            d['id'] = doc.id
            # Firestore timestamp to iso if present
            ts = d.get('timestamp')
            if hasattr(ts, 'isoformat'):
                try:
                    d['timestamp'] = ts.isoformat()
                except Exception:
                    pass
            results.append(d)

        return jsonify({'success': True, 'results': results}), 200

    except GcpNotFound:
        # Firestore not initialized – return empty list so UI can still render local stats
        print("Firestore DB not found while listing interview results – returning empty list.")
        return jsonify({
            'success': True,
            'results': [],
            'warning': 'FIRESTORE_DB_NOT_FOUND',
            'message': 'Cloud Firestore is not initialized for this project.'
        }), 200
    except Exception as e:
        print(f"List interview results error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/speech/synthesize', methods=['POST'])
@require_auth
def synthesize_speech():
    """Convert text to speech (TTS)"""
    try:
        data = request.json
        text = data.get('text')
        language = data.get('language', 'en')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Generate speech
        tts = gTTS(text=text, lang=language, slow=False)
        
        # Save to memory
        mp3_fp = io.BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        
        # Convert to base64
        audio_base64 = base64.b64encode(mp3_fp.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'audio': audio_base64,
            'format': 'mp3'
        }), 200
        
    except Exception as e:
        print(f"TTS error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# RESUME ANALYZER ENDPOINTS
# ============================================================================

@app.route('/api/resumes', methods=['GET'])
@require_auth
def list_resumes():
    """List all resumes uploaded by the current user"""
    try:
        if not db:
            return jsonify({'error': 'Database not initialized'}), 500
            
        resumes_ref = db.collection('resumes')
        query = resumes_ref.where('userId', '==', request.user_id).order_by('uploadedAt', direction=firestore.Query.DESCENDING)
        
        resumes = []
        for doc in query.stream():
            data = doc.to_dict()
            resumes.append({
                'id': doc.id,
                'originalFilename': data.get('originalFilename'),
                'uploadedAt': data.get('uploadedAt'),
                'fileType': data.get('fileType')
            })
            
        return jsonify({'resumes': resumes})
    except Exception as e:
        print(f"Error listing resumes: {e}")
        return jsonify({'error': 'Failed to list resumes'}), 500

@app.route('/api/resumes/<resume_id>', methods=['GET'])
@require_auth
def download_resume(resume_id):
    """Get a signed URL for downloading a specific resume file"""
    try:
        if not db or not bucket:
            return jsonify({'error': 'Service not initialized'}), 500
            
        # Get resume document
        doc_ref = db.collection('resumes').document(resume_id)
        doc = doc_ref.get()
        
        if not doc.exists:
            return jsonify({'error': 'Resume not found'}), 404
            
        data = doc.to_dict()
        
        # Verify ownership
        if data.get('userId') != request.user_id:
            return jsonify({'error': 'Unauthorized'}), 403
            
        storage_path = data.get('storagePath')
        if not storage_path:
            return jsonify({'error': 'File not found'}), 404
            
        # Generate a new signed URL
        blob = bucket.blob(storage_path)
        signed_url = blob.generate_signed_url(
            version="v4",
            expiration=3600,  # 1 hour
            method="GET"
        )
            
        return jsonify({
            'downloadUrl': signed_url,
            'originalFilename': data.get('originalFilename')
        })
        
    except Exception as e:
        print(f"Error getting resume download URL: {e}")
        return jsonify({'error': 'Failed to get resume download URL'}), 500

@app.route('/api/resumes/<resume_id>', methods=['DELETE'])
@require_auth
def delete_resume(resume_id):
    """Delete a resume file from Firebase Storage and its database entry"""
    try:
        if not db or not bucket:
            return jsonify({'error': 'Service not initialized'}), 500
            
        # Get resume document
        doc_ref = db.collection('resumes').document(resume_id)
        doc = doc_ref.get()
        
        if not doc.exists:
            return jsonify({'error': 'Resume not found'}), 404
            
        data = doc.to_dict()
        
        # Verify ownership
        if data.get('userId') != request.user_id:
            return jsonify({'error': 'Unauthorized'}), 403
            
        # Delete file from Firebase Storage
        storage_path = data.get('storagePath')
        if storage_path:
            blob = bucket.blob(storage_path)
            blob.delete()
            
        # Delete database entry
        doc_ref.delete()
        
        return jsonify({'success': True, 'message': 'Resume deleted successfully'})
        
    except Exception as e:
        print(f"Error deleting resume: {e}")
        return jsonify({'error': 'Failed to delete resume'}), 500

ALLOWED_EXTENSIONS = {'pdf', 'docx'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/resume/analyze', methods=['POST'])
@require_auth
def analyze_resume():
    """Analyze resume PDF/DOCX using Gemini AI"""
    try:
        print("\n=== Starting Resume Analysis ===")
        
        if 'resume' not in request.files:
            print("⚠ No file found in request")
            return jsonify({
                'error': 'No resume file provided',
                'received_files': list(request.files.keys())
            }), 400
            
        resume_file = request.files['resume']
        if not resume_file or not resume_file.filename:
            return jsonify({'error': 'No file selected'}), 400
            
        if not allowed_file(resume_file.filename):
            return jsonify({'error': 'Invalid file type. Only PDF and DOCX files are allowed'}), 400
            
        original_filename = secure_filename(resume_file.filename)
        file_extension = original_filename.rsplit('.', 1)[1].lower()
        
        print(f"Processing {file_extension.upper()} file: {original_filename}")
        resume_file.seek(0)  # Reset file pointer to beginning
        
        text = ""
        resume_file.seek(0)
        
        # Extract text based on file type
        if file_extension == 'txt':
            try:
                print("Processing TXT file...")
                text = resume_file.read().decode('utf-8')
            except Exception as txt_e:
                print(f"⚠ Text file reading error: {txt_e}")
                return jsonify({
                    'error': 'Could not read text file',
                    'code': 'TEXT_READ_ERROR',
                    'details': str(txt_e)
                }), 400
        elif file_extension == 'pdf':
            try:
                print("Processing PDF file...")
                pdf_reader = PyPDF2.PdfReader(resume_file)
                print(f"PDF has {len(pdf_reader.pages)} pages")
                
                for i, page in enumerate(pdf_reader.pages, 1):
                    page_text = page.extract_text() or ''
                    text += page_text
                    
            except Exception as pdf_e:
                print(f"⚠ PDF extraction error: {pdf_e}")
                return jsonify({
                    'error': 'Could not read PDF file',
                    'code': 'PDF_EXTRACTION_ERROR',
                    'details': str(pdf_e)
                }), 400
        
        elif file_extension == 'docx':
            try:
                # Save to a temporary file for docx2txt processing
                with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as tmp_file:
                    tmp_file.write(resume_file.read())
                    tmp_path = tmp_file.name
                
                text = docx2txt.process(tmp_path)
                
                # Clean up temporary file
                os.unlink(tmp_path)
                
            except Exception as docx_e:
                print(f"docx2txt error: {docx_e}")
                try:
                    os.unlink(tmp_path)
                except:
                    pass
                return jsonify({'error': 'Could not read DOCX file. Is it corrupt?'}), 400
        
        else:
            return jsonify({'error': 'Unsupported file format. Use PDF or DOCX'}), 400
        
        if not text.strip():
            return jsonify({'error': 'Could not extract text from resume (empty or garbled)'}), 400
        
        # Analyze with Gemini
        if gemini_model is None:
            print("⚠ Gemini AI model not available")
            return jsonify({
                'success': False,
                'error': 'AI analysis service not available',
                'code': 'GEMINI_NOT_CONFIGURED'
            }), 503
            
        print(f"Extracted text length: {len(text)} characters")
        if len(text.strip()) < 50:  # Sanity check for minimum content
            print("⚠ Extracted text too short or empty")
            return jsonify({
                'success': False,
                'error': 'Not enough text extracted from resume',
                'code': 'INSUFFICIENT_TEXT'
            }), 400
            
        # Create a properly structured response template for the prompt
        # NOTE: Removed the 'config' argument that caused the TypeError.
        # Relying on prompt engineering to force JSON format.
        prompt = f"""You are an AI resume analyzer. Your task is to analyze the resume and return ONLY a JSON object.

Resume Text:
{text[:4000]}

CRITICAL INSTRUCTIONS:
1. Return ONLY a JSON object - no explanations, no markdown
2. Do not include any text before or after the JSON
3. Scores must be integers between 0-100
4. Lists must contain strings of less than 100 characters

JSON Schema:
{{
    "overall_score": 0,
    "ats_score": 0,
    "strengths": [],
    "weaknesses": [],
    "suggestions": [],
    "keywords_found": [],
    "keywords_missing": [],
    "summary": ""
}}
"""
        
        
        try:
            # --- START: SIMPLE API CALL (avoids 'config' TypeError) ---
            print("Sending request to Gemini AI with prompt-based JSON enforcement...")
            response = gemini_model.generate_content(prompt)
            # --- END: SIMPLE API CALL ---

            if not response or not response.text:
                raise ValueError("Empty response from Gemini AI")
            
            response_text = response.text.strip()
            print(f"\nRaw Gemini response ({len(response_text)} chars):\n{response_text[:500]}")
            
            analysis = None
            print("\nProcessing Gemini response...")
            
            # This robust parsing logic remains to handle any remaining formatting issues
            try:
                # First attempt: Parse complete response
                try:
                    analysis = json.loads(response_text)
                    print("Successfully parsed complete response as JSON")
                except json.JSONDecodeError as e:
                    print(f"Complete parsing failed: {str(e)}")
                    
                    # Second attempt: Look for JSON in markdown blocks
                    if '```' in response_text:
                        print("Attempting to extract JSON from markdown...")
                        blocks = response_text.split('```')
                        for block in blocks:
                            if '{' in block and '}' in block:
                                json_start = block.find('{')
                                json_end = block.rfind('}') + 1
                                potential_json = block[json_start:json_end].strip()
                                try:
                                    analysis = json.loads(potential_json)
                                    print("Successfully parsed JSON from markdown block")
                                    break
                                except json.JSONDecodeError:
                                    continue
                    
                    # Third attempt: Find any valid JSON object
                    if not analysis and '{' in response_text and '}' in response_text:
                        print("Attempting to extract raw JSON...")
                        json_start = response_text.find('{')
                        json_end = response_text.rfind('}') + 1
                        potential_json = response_text[json_start:json_end].strip()
                        try:
                            analysis = json.loads(potential_json)
                            print("Successfully parsed raw JSON from text")
                        except json.JSONDecodeError as je:
                            print(f"Failed to parse raw JSON: {str(je)}")
                
                if not analysis:
                    # Final attempt: light cleanup (smart quotes, trailing commas) and retry
                    try:
                        cleaned = response_text
                        cleaned = cleaned.replace('\u201c', '"').replace('\u201d', '"').replace('\u2019', "'")
                        cleaned = cleaned.replace('“', '"').replace('”', '"').replace('’', "'")
                        cleaned = re.sub(r',\s*([}\]])', r'\1', cleaned)
                        if '{' in cleaned and '}' in cleaned:
                            js = cleaned[cleaned.find('{'):cleaned.rfind('}')+1]
                            analysis = json.loads(js)
                            print("Successfully parsed JSON after cleanup")
                    except Exception as _cleanup_err:
                        print(f"Cleanup parse failed: {_cleanup_err}")
                        # Do not raise; fall back to default structure below
                        analysis = None
                    
            except json.JSONDecodeError as je:
                print(f"⚠ JSON parsing error (Final Fallback): {str(je)}")
                # Continue to validation step which uses fallback
                pass # Fall through to normalization/validation

            # Define default fallback analysis structure
            fallback = {
                'overall_score': 70,
                'ats_score': 65,
                'strengths': ['Unable to parse detailed strengths'],
                'weaknesses': ['Resume analysis encountered an error'],
                'suggestions': ['Please try submitting the resume again'],
                'keywords_found': ['Error analyzing keywords'],
                'keywords_missing': ['Error analyzing missing skills'],
                'summary': 'Analysis failed due to technical error - please try again'
            }

            # Start normalization and validation
            if not analysis:
                print("⚠ Analysis object is still None. Using primary fallback.")
                analysis = {} # Start with empty dict if not parsed

            # Create a normalized structure
            normalized = {}
            
            # ----------------------------------------------------
            # Handle normalization and validation
            # ----------------------------------------------------
            
            # Handle numeric scores
            for score_field in ['overall_score', 'ats_score']:
                try:
                    score = analysis.get(score_field, 70)
                    if isinstance(score, str):
                        score = score.replace('%', '').strip()
                    score = float(score)
                    normalized[score_field] = min(100, max(0, int(score)))
                except (ValueError, TypeError):
                    normalized[score_field] = 70
                    
            # Handle list fields
            list_fields = ['strengths', 'weaknesses', 'suggestions', 'keywords_found', 'keywords_missing']
            for field in list_fields:
                values = analysis.get(field, [])
                if not isinstance(values, list):
                    values = [str(values)] if values else []
                
                cleaned_values = []
                for item in values:
                    item_str = str(item).strip()
                    if len(item_str) >= 3:
                        cleaned_values.append(item_str[:100])
                
                # Ensure minimum items using fallback
                while len(cleaned_values) < 3:
                    cleaned_values.append(fallback.get(field, [''])[min(len(cleaned_values), len(fallback.get(field, []))-1)])
                
                normalized[field] = cleaned_values[:5]
            
            # Handle summary
            summary = str(analysis.get('summary', '')).strip()
            if not summary or len(summary) < 20:
                summary = fallback['summary']
            normalized['summary'] = summary[:300]
            
            print("\nNormalized analysis:")
            print(json.dumps(normalized, indent=2))

            # Final response data
            response_data = {
                'overall_score': normalized['overall_score'],
                'ats_score': normalized['ats_score'],
                'strengths': normalized['strengths'],
                'weaknesses': normalized['weaknesses'],
                'suggestions': normalized['suggestions'],
                'keywords_found': normalized['keywords_found'],
                'keywords_missing': normalized['keywords_missing'],
                'summary': normalized['summary']
            }
            
            # Save to Firestore if available
            if db:
                try:
                    doc_ref = db.collection('users').document(request.user_id)
                    doc_ref.collection('resume_analyses').add({
                        'analysis': response_data,
                        'created_at': firestore.SERVER_TIMESTAMP
                    })
                except Exception as e:
                    print(f"Firestore save error: {e}")
                    # Continue even if save fails
            
            # Return final result
            return jsonify(response_data), 200
            
        except Exception as e:
            error_msg = str(e)
            print(f"⚠ Gemini API error: {str(e)}")
            print("Full error details:")
            traceback.print_exc()
            
            # Specific error handling for API/Rate limits
            if 'rate' in error_msg or 'quota' in error_msg:
                return jsonify({
                    'error': 'AI service quota exceeded',
                    'code': 'RATE_LIMIT_EXCEEDED',
                    'details': str(e)
                }), 429
            elif 'invalid' in error_msg.lower():
                return jsonify({
                    'error': 'Invalid request to AI service',
                    'code': 'INVALID_REQUEST',
                    'details': str(e)
                }), 400
            else:
                return jsonify({
                    'error': 'AI analysis failed',
                    'code': 'GEMINI_GENERATION_ERROR',
                    'details': error_msg
                }), 503
            
    except Exception as e:
        error_msg = str(e)
        print(f"⚠ Resume analysis error: {error_msg}")
        print("Full traceback:")
        traceback.print_exc()
        
        # Return a more informative error for parsing/IO issues
        if 'PyPDF2' in error_msg or 'PDF' in error_msg:
            return jsonify({'error': 'PDF parsing failed. Is the file corrupted?', 'details': error_msg}), 400
        elif 'docx2txt' in error_msg or 'DOCX' in error_msg:
            return jsonify({'error': 'DOCX parsing failed. Is the file corrupted?', 'details': error_msg}), 400
        else:
            return jsonify({'error': 'Resume analysis failed due to internal file processing error', 'details': error_msg}), 500

# ============================================================================
# JOB SCRAPING ENDPOINTS
# ============================================================================

@app.route('/api/jobs/search', methods=['GET'])
@require_auth
def search_jobs():
    """Aggregate job search across sources (Indeed, Naukri, LinkedIn) with graceful fallbacks"""
    try:
        query = request.args.get('query', 'software engineer')
        location = request.args.get('location', 'remote')
        # Allow caller to specify sources; include Unstop by default for broader coverage
        sources_param = request.args.get('sources', 'indeed,naukri,linkedin,unstop')
        # Fast-first-page mode and optional external URL resolution
        fast_param = request.args.get('fast', '0').strip().lower()
        resolve_param = request.args.get('resolve', '1').strip().lower()
        # Total result limit (soft); distributed across sources
        try:
            total_limit = int(request.args.get('limit', '60'))
        except Exception:
            total_limit = 60
        total_limit = max(10, min(150, total_limit))
        # Simple server-side pagination controls
        try:
            page = int(request.args.get('page', '1'))
        except Exception:
            page = 1
        page = max(1, page)
        try:
            page_size = int(request.args.get('page_size', '30'))
        except Exception:
            page_size = 30
        page_size = max(6, min(120, page_size))
        sources = [s.strip().lower() for s in sources_param.split(',') if s.strip()]
        # Fetch more from each source up to the requested page to allow slicing later
        # Be a little more aggressive to avoid tiny result sets
        per_source_page_limit = max(20, (page_size + max(1, len(sources)) - 1) // max(1, len(sources)))
        # Grow per-source fetch depth with each page to discover more unique jobs
        per_source_limit = per_source_page_limit * (page + 1)
        # Fetch deeper as page increases so subsequent pages explore more source pages
        attempts_limit = max(5, min(12, page * 4))

        is_fast = (page == 1 and fast_param in ('1', 'true', 'yes'))
        # Timeouts for scraping and resolution
        SCRAPE_TIMEOUT = 6 if is_fast else 10
        RESOLVE_TIMEOUT = 5 if is_fast else 8
        # Budget for resolving external apply URLs
        if resolve_param in ('0', 'false', 'no'):
            RESOLVE_BUDGET = 0
        else:
            RESOLVE_BUDGET = 6 if is_fast else 12

        def make_id(prefix, idx):
            return f"{prefix}_{idx}_{int(datetime.now().timestamp())}_{uuid.uuid4().hex[:6]}"

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }

        platform_domains = {
            'indeed.com', 'www.indeed.com',
            'linkedin.com', 'www.linkedin.com',
            'naukri.com', 'www.naukri.com',
            'unstop.com', 'www.unstop.com'
        }

        def is_platform_url(u: str) -> bool:
            try:
                netloc = urlparse(u).netloc.lower()
                # strip leading subdomains like m., in., etc. when matching base domain
                parts = netloc.split('.')
                base = '.'.join(parts[-2:]) if len(parts) >= 2 else netloc
                return netloc in platform_domains or base in platform_domains
            except Exception:
                return False

        def follow_redirect(u: str, max_hops=3, timeout=RESOLVE_TIMEOUT):
            try:
                session = requests.Session()
                session.headers.update(headers)
                resp = session.get(u, allow_redirects=True, timeout=timeout)
                final_url = resp.url
                return final_url
            except Exception:
                return None

        def find_external_in_anchors(soup: BeautifulSoup, base_url: str):
            try:
                # Look for common apply anchors, prefer external domains
                candidates = []
                for a in soup.find_all('a', href=True):
                    text = (a.get_text(strip=True) or '').lower()
                    href = a['href']
                    if not href:
                        continue
                    # absolute-ize relative links
                    href_abs = urljoin(base_url, href)
                    if any(k in text for k in ['apply', 'apply now', 'apply on company', 'company site']):
                        candidates.append(href_abs)
                # prefer first non-platform link
                for c in candidates:
                    if not is_platform_url(c):
                        return c
                # If none, try following first candidate and see if it exits the platform
                for c in candidates:
                    final = follow_redirect(c)
                    if final and not is_platform_url(final):
                        return final
                return None
            except Exception:
                return None

        def resolve_company_apply_url(source: str, u: str):
            """Best-effort: return external company apply URL for a platform job URL, else None."""
            if not u:
                return None
            try:
                # If URL already points off-platform, keep it
                if not is_platform_url(u):
                    return u
                # Quick win: follow redirect and accept if off-platform
                final = follow_redirect(u, timeout=6)
                if final and final != u and not is_platform_url(final):
                    return final

                # Fetch page HTML and try to locate apply anchors / JSON hints
                r = requests.get(u, headers=headers, timeout=RESOLVE_TIMEOUT)
                if r.status_code != 200:
                    return None
                html = r.text
                soup = BeautifulSoup(html, 'html.parser')

                # Common anchor patterns
                ext = find_external_in_anchors(soup, u)
                if ext:
                    return ext

                # JSON-based patterns per source
                if source.lower() == 'linkedin':
                    # Look for applyUrl/companyApplyUrl in embedded JSON
                    m = re.search(r'"(companyApplyUrl|applyUrl)"\s*:\s*"(https?:\\?/\\?/[^\"]+)"', html)
                    if m:
                        val = m.group(2).replace('\\/', '/')
                        val = unquote(val)
                        if not is_platform_url(val):
                            return val
                elif source.lower() == 'indeed':
                    # Indeed sometimes embeds targetURL in scripts
                    m = re.search(r'"targetUrl"\s*:\s*"(https?:\\?/\\?/[^\"]+)"', html, re.IGNORECASE)
                    if m:
                        val = m.group(1).replace('\\/', '/')
                        val = unquote(val)
                        if not is_platform_url(val):
                            return val
                elif source.lower() == 'naukri':
                    # Look for redirectUrl params or external anchors
                    m = re.search(r'(?:redirectUrl|url)=([^&"\s]+)', html, re.IGNORECASE)
                    if m:
                        val = unquote(m.group(1))
                        if val and not is_platform_url(val):
                            return val
                return None
            except Exception:
                return None

        def scrape_indeed(q, loc, limit=20, attempts=3):
            try:
                out = []
                # Indeed paginates with 'start' increments (approx 10 per page)
                start = 0
                page_attempts = 0
                while len(out) < limit and page_attempts < attempts:
                    url = 'https://www.indeed.com/jobs'
                    params = { 'q': q, 'l': loc, 'start': start }
                    r = requests.get(url, headers=headers, params=params, timeout=SCRAPE_TIMEOUT)
                    r.raise_for_status()
                    soup = BeautifulSoup(r.content, 'html.parser')
                    cards = soup.find_all('div', class_='job_seen_beacon')
                    if not cards:
                        break
                    for i, card in enumerate(cards):
                        try:
                            title_elem = card.find('h2', class_='jobTitle')
                            company_elem = card.find('span', class_='companyName')
                            location_elem = card.find('div', class_='companyLocation')
                            link_elem = card.find('a', href=True)
                            if not title_elem or not company_elem:
                                continue
                            href = link_elem['href'] if link_elem else None
                            if href and href.startswith('/'):
                                href = 'https://www.indeed.com' + href
                            out.append({
                                'id': make_id('indeed', i + start),
                                'title': title_elem.get_text(strip=True),
                                'company': company_elem.get_text(strip=True),
                                'location': (location_elem.get_text(strip=True) if location_elem else loc or 'Remote'),
                                'source': 'Indeed',
                                'posted': 'Recently',
                                'apply_url': href or (url + f"?q={q}&l={loc}")
                            })
                            if len(out) >= limit:
                                break
                        except Exception:
                            continue
                    start += 10
                    page_attempts += 1
                return out[:limit]
            except Exception:
                return []

        def scrape_naukri(q, loc, limit=20):
            try:
                # Construct Naukri search URL (best-effort; site may change)
                q_slug = q.replace(' ', '-')
                loc_slug = (loc or '').replace(',', '').replace(' ', '-')
                base = f"https://www.naukri.com/{q_slug}-jobs-in-{loc_slug}" if loc_slug else f"https://www.naukri.com/{q_slug}-jobs"
                r = requests.get(base, headers=headers, timeout=SCRAPE_TIMEOUT)
                r.raise_for_status()
                soup = BeautifulSoup(r.content, 'html.parser')
                out = []
                # Try common patterns
                for i, a in enumerate(soup.select('a.title, a.jd-link, a.title.fw500, a[href*="/job-listings/"]'), start=0):
                    try:
                        title = a.get_text(strip=True)
                        href = a.get('href')
                        if not title or not href:
                            continue
                        # Company is often near the title with selector 'a.subTitle'; try multiple selectors around the card
                        card = a
                        # Walk up a few levels to find a container
                        for _ in range(4):
                            if not card or not getattr(card, 'parent', None):
                                break
                            card = card.parent
                            if getattr(card, 'attrs', None) and (
                                'jobTuple' in ' '.join(card.get('class', [])) or
                                'list' in ' '.join(card.get('class', [])) or
                                card.name in ('article', 'li', 'div')
                            ):
                                break

                        company_elem = None
                        if card:
                            company_elem = (
                                card.select_one('a.subTitle') or
                                card.select_one('span.comp-name') or
                                card.select_one('a.comp-name') or
                                card.select_one('div.comp-name') or
                                card.select_one('span.companyName') or
                                card.select_one('a.companyName')
                            )
                        if not company_elem:
                            # fallback: look next to the title anchor
                            sib = a.find_next('a', class_='subTitle')
                            company_elem = company_elem or sib
                        company = (company_elem.get_text(strip=True) if company_elem else '').strip() or 'Unknown'
                        out.append({
                            'id': make_id('naukri', i),
                            'title': title,
                            'company': company,
                            'location': loc or 'India',
                            'source': 'Naukri',
                            'posted': 'Recently',
                            'apply_url': href
                        })
                        if len(out) >= limit:
                            break
                    except Exception:
                        continue
                return out
            except Exception:
                return []

        def scrape_linkedin(q, loc, limit=20, attempts=3):
            try:
                out = []
                start = 0
                page_size = 25
                page_attempts = 0
                while len(out) < limit and page_attempts < attempts:
                    api_url = 'https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search'
                    params = { 'keywords': q, 'location': loc, 'start': start }
                    r = requests.get(api_url, headers=headers, params=params, timeout=SCRAPE_TIMEOUT)
                    if r.status_code != 200:
                        break
                    soup = BeautifulSoup(r.text, 'html.parser')
                    anchors = soup.select('a[href*="/jobs/view/"]')
                    if not anchors:
                        break
                    for i, a in enumerate(anchors, start=0):
                        try:
                            title = a.get_text(strip=True)
                            href = a.get('href')
                            if href and href.startswith('/'):
                                href = 'https://www.linkedin.com' + href
                            if not title or not href:
                                continue
                            # Try to extract company and location from the surrounding card
                            card = a
                            for _ in range(6):
                                if not card or not getattr(card, 'parent', None):
                                    break
                                card = card.parent
                                classes = ' '.join(card.get('class', [])) if getattr(card, 'attrs', None) else ''
                                if any(k in classes for k in ['base-card', 'job-search-card', 'result-card']):
                                    break
                            company = None
                            location_text = None
                            if card:
                                comp_tag = (
                                    card.select_one('.base-search-card__subtitle a') or
                                    card.select_one('.base-search-card__subtitle') or
                                    card.select_one('.job-search-card__subtitle a') or
                                    card.select_one('.result-card__subtitle a')
                                )
                                if comp_tag:
                                    company = comp_tag.get_text(strip=True)
                                loc_tag = (
                                    card.select_one('.job-search-card__location') or
                                    card.select_one('.base-search-card__metadata span')
                                )
                                if loc_tag:
                                    location_text = loc_tag.get_text(strip=True)
                            company = (company or '').strip() or 'Unknown'
                            job_loc = (location_text or loc or 'Remote')
                            out.append({
                                'id': make_id('linkedin', start + i),
                                'title': title,
                                'company': company,
                                'location': job_loc,
                                'source': 'LinkedIn',
                                'posted': 'Recently',
                                'apply_url': href
                            })
                            if len(out) >= limit:
                                break
                        except Exception:
                            continue
                    start += page_size
                    page_attempts += 1
                return out[:limit]
            except Exception:
                return []

        def scrape_unstop(q, loc, limit=20):
            """Best-effort scrape for Unstop jobs listings."""
            try:
                # Search URL patterns on Unstop; use a keyword-focused query
                # Note: Unstop may change DOM often; selectors are defensive with multiple fallbacks.
                url = f"https://unstop.com/jobs?searchTerm={q}"
                r = requests.get(url, headers=headers, timeout=SCRAPE_TIMEOUT)
                r.raise_for_status()
                soup = BeautifulSoup(r.text, 'html.parser')
                out = []
                # Candidate anchors for job cards
                anchors = soup.select('a[href*="/jobs/"]') or soup.select('a[href*="/job/"]') or soup.select('a[href*="/opportunities/"]')
                for i, a in enumerate(anchors):
                    try:
                        title = a.get_text(strip=True)
                        href = a.get('href')
                        if not title or not href:
                            continue
                        if href.startswith('/'):
                            href = 'https://unstop.com' + href
                        # Walk up to find company and location hints
                        card = a
                        for _ in range(6):
                            if not card or not getattr(card, 'parent', None):
                                break
                            card = card.parent
                            classes = ' '.join(card.get('class', [])) if getattr(card, 'attrs', None) else ''
                            if any(k in classes for k in ['opportunity-card', 'opportunity', 'card', 'list-item']):
                                break

                        company = None
                        job_loc = None
                        if card:
                            comp_tag = (
                                card.select_one('.company') or
                                card.select_one('.organization-name') or
                                card.select_one('[data-testid="company-name"]') or
                                card.select_one('.subtitle')
                            )
                            if comp_tag:
                                company = comp_tag.get_text(strip=True)
                            loc_tag = (
                                card.select_one('.location') or
                                card.select_one('[data-testid="job-location"]') or
                                card.select_one('.job-location')
                            )
                            if loc_tag:
                                job_loc = loc_tag.get_text(strip=True)

                        out.append({
                            'id': make_id('unstop', i),
                            'title': title,
                            'company': (company or '').strip() or 'Unknown',
                            'location': job_loc or loc or 'India',
                            'source': 'Unstop',
                            'posted': 'Recently',
                            'apply_url': href
                        })
                        if len(out) >= limit:
                            break
                    except Exception:
                        continue
                return out
            except Exception:
                return []

        results = []
        fast_quota_met = False
        if 'indeed' in sources:
            results.extend(scrape_indeed(query, location, limit=per_source_limit, attempts=attempts_limit))
            fast_quota_met = is_fast and (len(results) >= page_size)
        if 'naukri' in sources and not fast_quota_met:
            results.extend(scrape_naukri(query, location, limit=per_source_limit))
            fast_quota_met = is_fast and (len(results) >= page_size)
        if 'linkedin' in sources and not fast_quota_met:
            results.extend(scrape_linkedin(query, location, limit=per_source_limit, attempts=attempts_limit))
            fast_quota_met = is_fast and (len(results) >= page_size)
        if 'unstop' in sources and not fast_quota_met:
            results.extend(scrape_unstop(query, location, limit=per_source_limit))

        # If everything failed, provide a basic fallback so UI remains useful
        if not results:
            results = [
                {
                    'id': make_id('fallback', 1),
                    'title': 'Software Engineer',
                    'company': 'Tech Corp',
                    'location': location or 'Remote',
                    'source': 'Fallback',
                    'posted': 'Today',
                    'apply_url': f'https://www.google.com/search?q={query.replace(" ", "+")}+jobs+in+{(location or "").replace(" ", "+")}'
                },
                {
                    'id': make_id('fallback', 2),
                    'title': 'Frontend Developer',
                    'company': 'Startup Inc',
                    'location': location or 'Remote',
                    'source': 'Fallback',
                    'posted': '2 days ago',
                    'apply_url': f'https://www.google.com/search?q={query.replace(" ", "+")}+jobs+in+{(location or "").replace(" ", "+")}'
                }
            ]

        # Deduplicate roughly by title|company|location|source (allowing the same role from different sources)
        seen = set()
        deduped = []
        for j in results:
            key = f"{j.get('title','').lower()}|{j.get('company','').lower()}|{j.get('location','').lower()}|{j.get('source','').lower()}"
            if key in seen:
                continue
            seen.add(key)
            deduped.append(j)

        # Slice for the requested page
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        page_items = deduped[start_idx:end_idx]

        # Best-effort: resolve company apply URLs for first N visible jobs to balance performance
        try:
            budget = RESOLVE_BUDGET  # limit number of resolutions per request
            for j in page_items[:budget]:
                src = j.get('source', '')
                href = j.get('apply_url')
                resolved = resolve_company_apply_url(src, href)
                if resolved and not is_platform_url(resolved):
                    j['external_apply_url'] = resolved
        except Exception:
            pass

        # If initial pages produce fewer than a full page, allow a couple of deeper probes
        provisional_more = (len(deduped) > end_idx)
        # Allow probing next page in early pages even if current slice is small or empty
        probe_more = (page < 3 and len(deduped) < page * page_size)
        has_more = provisional_more or probe_more
        return jsonify({'success': True, 'jobs': page_items, 'count': len(page_items), 'has_more': has_more, 'total': len(deduped), 'page': page, 'page_size': page_size}), 200

    except Exception:
        print(f"Job search error: {traceback.format_exc()}")
        return jsonify({
            'success': True,
            'jobs': [],
            'count': 0,
            'note': 'Search failed unexpectedly'
        }), 200

# ============================================================================
# AI QUIZ ENDPOINTS
# ============================================================================

@app.route('/api/quiz/generate', methods=['POST'])
@require_auth
def generate_quiz():
    """Generate AI quiz using Gemini"""
    try:
        data = request.json
        topic = data.get('topic', 'Python Programming')
        difficulty = data.get('difficulty', 'medium')
        num_questions = data.get('num_questions', 10)
        
        if gemini_model is None:
            return jsonify({'error': 'Gemini AI not configured'}), 503
        
        prompt = f"""Generate {num_questions} multiple choice questions about {topic}.
Difficulty: {difficulty}

Return as JSON array:
[{{
    "id": 1,
    "question": "What is...",
    "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
    "correct_answer": "B",
    "explanation": "Because..."
}}]
"""
        
        response = gemini_model.generate_content(prompt)
        quiz_text = response.text.strip()
        
        # Extract JSON
        if "```json" in quiz_text:
            quiz_text = quiz_text.split("```json")[1].split("```")[0].strip()
        elif "```" in quiz_text:
            quiz_text = quiz_text.split("```")[1].split("```")[0].strip()
        
        questions = json.loads(quiz_text)
        
        # Save quiz to Firestore
        if db:
            quiz_ref = db.collection('quizzes').add({
                'topic': topic,
                'difficulty': difficulty,
                'questions': questions,
                'created_by': request.user_id,
                'created_at': firestore.SERVER_TIMESTAMP
            })
            quiz_id = quiz_ref[1].id
        else:
            quiz_id = f"quiz_{datetime.now().timestamp()}"
        
        return jsonify({
            'success': True,
            'quiz_id': quiz_id,
            'questions': questions
        }), 200
        
    except Exception as e:
        print(f"Quiz generation error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/quiz/submit', methods=['POST'])
@require_auth
def submit_quiz():
    """Submit quiz answers and get score"""
    try:
        data = request.json
        quiz_id = data.get('quiz_id')
        answers = data.get('answers')  # {question_id: answer}
        questions = data.get('questions')
        
        # Calculate score
        correct = 0
        total = len(questions)
        results = []
        
        for q in questions:
            # Handle option keys gracefully (A, B, C, D) or direct answer text
            user_answer = answers.get(str(q['id']))
            # Normalize correct answer lookup if necessary, assuming q['correct_answer'] is the expected value/text
            is_correct = user_answer == q['correct_answer']
            if is_correct:
                correct += 1
            
            results.append({
                'question_id': q['id'],
                'correct': is_correct,
                'user_answer': user_answer,
                'correct_answer': q['correct_answer'],
                'explanation': q.get('explanation', '')
            })
        
        score = (correct / total) * 100 if total > 0 else 0
        
        # Save result
        if db:
            db.collection('users').document(request.user_id).collection('quiz_results').add({
                'quiz_id': quiz_id,
                'score': score,
                'correct': correct,
                'total': total,
                'results': results,
                'timestamp': firestore.SERVER_TIMESTAMP
            })
        
        return jsonify({
            'success': True,
            'score': score,
            'correct': correct,
            'total': total,
            'results': results
        }), 200
        
    except Exception as e:
        print(f"Quiz submission error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# ROADMAP ENDPOINTS
# ============================================================================

@app.route('/api/roadmap/generate', methods=['POST'])
@require_auth
def generate_roadmap():
    """Generate learning roadmap using Gemini"""
    try:
        data = request.json
        target_role = data.get('role', 'Software Engineer')
        current_level = data.get('level', 'beginner')
        
        if gemini_model is None:
            return jsonify({'error': 'Gemini AI not configured'}), 503
        
        prompt = f"""Create a detailed learning roadmap for becoming a {target_role}.
Current level: {current_level}

Return as JSON:
{{
    "role": "{target_role}",
    "phases": [
        {{
            "phase": 1,
            "title": "Fundamentals",
            "duration": "3 months",
            "topics": ["Topic 1", "Topic 2"],
            "resources": ["Resource 1", "Resource 2"],
            "milestones": ["Milestone 1"]
        }}
    ]
}}
"""
        
        response = gemini_model.generate_content(prompt)
        if not response or not getattr(response, 'text', None):
            raise ValueError("Empty response from Gemini AI")

        roadmap_text = response.text.strip()

        # --- Robust JSON extraction & parsing ---
        parsed = None

        # Attempt 1: direct parse
        try:
            parsed = json.loads(roadmap_text)
        except json.JSONDecodeError:
            parsed = None

        # Attempt 2: extract from fenced code blocks
        if parsed is None and '```' in roadmap_text:
            blocks = roadmap_text.split('```')
            for block in blocks:
                block_stripped = block.strip()
                if not block_stripped:
                    continue
                # Prefer json-tagged first
                if block_stripped.lower().startswith('json'):
                    candidate = block_stripped[4:].strip()
                else:
                    candidate = block_stripped
                try:
                    parsed = json.loads(candidate)
                    break
                except json.JSONDecodeError:
                    # Try to slice between outermost braces
                    if '{' in candidate and '}' in candidate:
                        try:
                            js = candidate[candidate.find('{'):candidate.rfind('}')+1]
                            parsed = json.loads(js)
                            break
                        except json.JSONDecodeError:
                            pass

        # Attempt 3: bracket matching to find first JSON object/array in text
        if parsed is None:
            s = roadmap_text
            for opener, closer in [("{", "}"), ("[", "]")]:
                try:
                    start = s.index(opener)
                except ValueError:
                    continue
                depth = 0
                in_string = False
                escape = False
                for i in range(start, len(s)):
                    ch = s[i]
                    if escape:
                        escape = False
                        continue
                    if ch == '\\':
                        escape = True
                        continue
                    if ch == '"':
                        in_string = not in_string
                        continue
                    if in_string:
                        continue
                    if ch == opener:
                        depth += 1
                    elif ch == closer:
                        depth -= 1
                        if depth == 0:
                            candidate = s[start:i+1]
                            try:
                                parsed = json.loads(candidate)
                                break
                            except json.JSONDecodeError:
                                parsed = None
                                break
                if parsed is not None:
                    break

        # Attempt 4: light cleanup (smart quotes, trailing commas) then parse
        if parsed is None:
            cleaned = roadmap_text
            # Replace smart quotes with normal quotes
            cleaned = cleaned.replace('\u201c', '"').replace('\u201d', '"').replace('\u2019', "'")
            cleaned = cleaned.replace('“', '"').replace('”', '"').replace('’', "'")
            # Remove trailing commas before } or ]
            cleaned = re.sub(r',\s*([}\]])', r'\1', cleaned)
            # Try same bracket slicing on cleaned text
            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError:
                if '{' in cleaned and '}' in cleaned:
                    try:
                        js = cleaned[cleaned.find('{'):cleaned.rfind('}')+1]
                        parsed = json.loads(js)
                    except json.JSONDecodeError:
                        parsed = None

        if parsed is None:
            # Provide helpful debugging details (trimmed) instead of raw 500
            snippet = roadmap_text[:500]
            raise ValueError(f"Failed to parse JSON from AI response. Preview: {snippet}")

        roadmap = parsed
        
        return jsonify({
            'success': True,
            'roadmap': roadmap
        }), 200
        
    except Exception as e:
        print(f"Roadmap generation error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# CONTACT & REPORT ENDPOINTS
# ============================================================================

def _optional_user_id_from_header():
    """Best-effort: extract user id from Authorization header if present; otherwise None.
    Does not error on failure (keeps contact endpoint usable for logged-out users).
    """
    try:
        auth_header = request.headers.get('Authorization', '').strip()
        if not auth_header:
            return None
        token, err = parse_auth_header(auth_header)
        if err:
            return None
        decoded = auth.verify_id_token(token, clock_skew_seconds=10)
        return decoded.get('uid') if decoded else None
    except Exception:
        return None


def send_email(subject: str, body: str, to_addrs, cc_addrs=None, reply_to=None):
    """Send an email using configured SMTP settings.
    Returns (success: bool, error: Optional[str]). If SMTP is not configured, returns (False, 'SMTP_NOT_CONFIGURED').
    """
    try:
        if not SMTP_HOST or not SMTP_USER or not SMTP_PASS:
            return False, 'SMTP_NOT_CONFIGURED'

        # Normalize recipients
        to_list = to_addrs if isinstance(to_addrs, list) else [to_addrs]
        cc_list = cc_addrs if (cc_addrs and isinstance(cc_addrs, list)) else ([cc_addrs] if isinstance(cc_addrs, str) else [])
        from_addr = SMTP_FROM or SMTP_USER

        msg = EmailMessage()
        msg['Subject'] = subject
        msg['From'] = from_addr
        msg['To'] = ', '.join(to_list)
        if cc_list:
            msg['Cc'] = ', '.join(cc_list)
        if reply_to:
            msg['Reply-To'] = reply_to
        msg.set_content(body)

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=12) as server:
            if SMTP_USE_TLS:
                server.starttls()
            server.login(SMTP_USER, SMTP_PASS)
            all_rcpts = to_list + cc_list
            server.send_message(msg, from_addr=from_addr, to_addrs=all_rcpts)
        return True, None
    except Exception as e:
        print(f"[email] send failed: {e}")
        return False, str(e)


@app.route('/api/contact/report', methods=['POST'])
def contact_report():
    """Receive Contact & Report submissions. Stores in Firestore when available,
    otherwise appends to a local JSONL file as a soft fallback. Also attempts to
    email the submission to SUPPORT_EMAIL and optionally CC the user.
    Auth is optional; if a valid token is provided, the submission is associated with the user.
    """
    try:
        payload = request.get_json(silent=True) or {}
        name = str(payload.get('name') or '').strip()
        email = str(payload.get('email') or '').strip()
        issue_type = str(payload.get('type') or 'General Inquiry').strip()
        priority = str(payload.get('priority') or 'Normal').strip()
        message = str(payload.get('message') or '').strip()
        send_copy = bool(payload.get('sendCopy') or payload.get('send_copy') or False)

        # Basic validation
        if not email or not message:
            return jsonify({'success': False, 'error': 'Email and message are required.'}), 400
        # Minimal email sanity check
        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
            return jsonify({'success': False, 'error': 'Please enter a valid email address.'}), 400
        if len(message) > 5000:
            return jsonify({'success': False, 'error': 'Message is too long (max 5000 characters).'}), 400

        user_id = _optional_user_id_from_header()
        meta = {
            'ip': request.headers.get('X-Forwarded-For', request.remote_addr),
            'user_agent': request.headers.get('User-Agent'),
            'referer': request.headers.get('Referer')
        }

        doc = {
            'name': name or None,
            'email': email,
            'type': issue_type,
            'priority': priority,
            'message': message,
            'send_copy': bool(send_copy),
            'userId': user_id,
            'created_at': firestore.SERVER_TIMESTAMP if db else datetime.utcnow().isoformat(),
            'meta': meta
        }

        # Store in Firestore (preferred), else local JSONL
        stored = False
        warning = None
        doc_id = None

        if db is not None:
            try:
                added = db.collection('contact_reports').add(doc)
                doc_id = added[1].id if isinstance(added, tuple) else None
                stored = True
            except GcpNotFound:
                warning = 'FIRESTORE_DB_NOT_FOUND'
            except Exception as e:
                print(f"[contact_report] Firestore save failed: {e}")
                warning = 'FIRESTORE_SAVE_FAILED'

        if not stored:
            try:
                local_dir = os.path.join(app.root_path, 'uploads')
                os.makedirs(local_dir, exist_ok=True)
                line = dict(doc)
                if line.get('created_at') is not None and not isinstance(line['created_at'], str):
                    try:
                        line['created_at'] = datetime.utcnow().isoformat()
                    except Exception:
                        line['created_at'] = None
                with open(os.path.join(local_dir, 'contact_reports.jsonl'), 'a', encoding='utf-8') as f:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                stored = True
                if not warning:
                    warning = 'LOCAL_APPEND'
            except Exception as e:
                print(f"[contact_report] Local append failed: {e}")
                return jsonify({'success': False, 'error': 'Could not store your message. Please try again later.'}), 500

        # Attempt to send email notification
        subject = f"[Contact] {issue_type} - {priority}"
        created_str = datetime.utcnow().isoformat()
        body = (
            f"A new Contact & Report submission was received.\n\n"
            f"Name: {name or 'N/A'}\n"
            f"Email: {email}\n"
            f"User ID: {user_id or 'Anonymous'}\n"
            f"Type: {issue_type}\n"
            f"Priority: {priority}\n"
            f"Created: {created_str}\n"
            f"\nMessage:\n{message}\n\n"
            f"Meta: {json.dumps(meta, ensure_ascii=False)}\n"
            f"Doc ID: {doc_id or 'N/A'}\n"
        )

        cc_list = [email] if send_copy and email else None
        emailed, email_error = send_email(subject, body, SUPPORT_EMAIL, cc_addrs=cc_list, reply_to=email or None)

        resp = {'success': True, 'id': doc_id, 'emailed': bool(emailed)}
        if warning:
            resp['warning'] = warning
        if not emailed and email_error:
            resp['email_warning'] = email_error
        return jsonify(resp), 201

    except Exception as e:
        print(f"[contact_report] Error: {traceback.format_exc()}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================================================
# STATIC FILES & FRONTEND
# ============================================================================

@app.route('/')
def serve_index():
    """Serve the main HTML file with no-cache headers to avoid stale UI"""
    resp = send_from_directory('.', 'index.html')
    try:
        resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        resp.headers['Pragma'] = 'no-cache'
        resp.headers['Expires'] = '0'
    except Exception:
        pass
    return resp

@app.route('/<path:path>')
def serve_static(path):
    """Serve static files (disable cache for html/js/css to ensure latest changes)"""
    # Simple path traversal protection (though send_from_directory should handle much of it)
    if '..' in path or path.startswith('/'):
        return jsonify({'error': 'Invalid path'}), 400

    resp = send_from_directory('.', path)
    try:
        if any(path.endswith(ext) for ext in ('.html', '.js', '.css')):
            resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
            resp.headers['Pragma'] = 'no-cache'
            resp.headers['Expires'] = '0'
    except Exception:
        pass
    return resp

# ============================================================================
# HEALTH CHECK
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'services': {
            'firebase': db is not None,
            'gemini': gemini_model is not None
        }
    }), 200

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file size too large error"""
    return jsonify({
        'error': 'File too large',
        'code': 'FILE_TOO_LARGE',
        'details': 'Maximum file size is 10MB'
    }), 413

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Resource not found',
        'code': 'NOT_FOUND'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    print(f"Internal Server Error: {error}")
    print(traceback.format_exc())
    return jsonify({
        'error': 'Internal server error',
        'code': 'INTERNAL_ERROR'
    }), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    port = int(os.getenv('PORT', 8080))
    # Note: debug=True should be turned off in production
    app.run(host='0.0.0.0', port=port, debug=True)

# ============================================================================
# APP INITIALIZATION
# ============================================================================

# Ensure upload directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESUME_FOLDER'], exist_ok=True)

if __name__ == '__main__':
    port = int(os.getenv('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=True)

# ============================================================================
# DEBUG ENDPOINTS (optional)
# ============================================================================

@app.route('/api/debug/ffmpeg', methods=['GET'])
def debug_ffmpeg():
    """Return ffmpeg/ffprobe detection and version info to help troubleshoot Windows PATH issues."""
    data = dict(FFMPEG_INFO)
    try:
        out = subprocess.run([FFMPEG_INFO.get('ffmpeg_path') or 'ffmpeg', '-version'], capture_output=True, text=True, timeout=3)
        data['ffmpeg_version'] = (out.stdout or out.stderr).splitlines()[0] if (out.stdout or out.stderr) else None
    except Exception as e:
        data['ffmpeg_version_error'] = str(e)
    try:
        outp = subprocess.run([FFMPEG_INFO.get('ffprobe_path') or 'ffprobe', '-version'], capture_output=True, text=True, timeout=3)
        data['ffprobe_version'] = (outp.stdout or outp.stderr).splitlines()[0] if (outp.stdout or outp.stderr) else None
    except Exception as e:
        data['ffprobe_version_error'] = str(e)
    data['PATH_head'] = os.environ.get('PATH', '')[:400]
    return jsonify({'success': True, 'ffmpeg': data}), 200