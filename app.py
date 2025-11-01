from flask import Flask, render_template, request, jsonify
import json
import os
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import tempfile
import re

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# ============================================
# 🎤 VOICE API CONFIGURATION
# ============================================

VOICE_PROVIDER = 'assemblyai'
ASSEMBLYAI_API_KEY = 'dae66bb10cf149019ac63fa505a4ede1'

# For better security, use environment variables:
# ASSEMBLYAI_API_KEY = os.getenv('ASSEMBLYAI_API_KEY', 'your_key_here')

print(f"🎤 Voice Provider: {VOICE_PROVIDER}")
print(f"🔑 API Key Configured: {'Yes' if ASSEMBLYAI_API_KEY else 'No'}")

# ============================================

DATA_FILE = 'shop_voice_data.json'
# Word to number conversion dictionary
WORD_TO_NUM = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
    'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19, 'twenty': 20,
    'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60, 'seventy': 70,
    'eighty': 80, 'ninety': 90, 'hundred': 100, 'thousand': 1000
}

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'r') as f:
            return json.load(f)
    return {
        'bills': [],
        'customers': {},
        'inventory': [
            {'id': 1, 'name': 'Rice', 'category': 'Groceries', 'price': 45, 'stock': 50},
            {'id': 2, 'name': 'Dal', 'category': 'Groceries', 'price': 80, 'stock': 30},
            {'id': 3, 'name': 'Cooking Oil', 'category': 'Groceries', 'price': 120, 'stock': 25},
            {'id': 4, 'name': 'Coca Cola', 'category': 'Beverages', 'price': 40, 'stock': 100},
            {'id': 5, 'name': 'Biscuits', 'category': 'Snacks', 'price': 25, 'stock': 75}
        ]
    }

def save_data(data):
    with open(DATA_FILE, 'w') as f:
        json.dump(data, f, indent=2)

# ============================================
# 🎤 VOICE-TO-TEXT API ENDPOINT (AssemblyAI)
# ============================================

@app.route('/api/voice-to-text', methods=['POST'])
def voice_to_text():
    """
    Convert audio file to text using AssemblyAI
    Accepts: audio file (WAV, MP3, etc.)
    Returns: { "success": true, "text": "transcribed text", "provider": "assemblyai" }
    """
    temp_path = None
    try:
        print("📥 Received voice-to-text request")
        
        # Check if audio file is present
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided', 'success': False}), 400
        
        audio_file = request.files['audio']
        
        if audio_file.filename == '':
            return jsonify({'error': 'Empty filename', 'success': False}), 400
        
        # Validate API key
        if not ASSEMBLYAI_API_KEY or ASSEMBLYAI_API_KEY == 'YOUR_KEY_HERE':
            return jsonify({
                'error': 'AssemblyAI API key not configured. Please add your API key in app.py',
                'success': False
            }), 500
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_audio:
            audio_file.save(temp_audio.name)
            temp_path = temp_audio.name
        
        print(f"💾 Saved audio to: {temp_path}")
        print(f"📊 Using AssemblyAI API...")
        
        # Use AssemblyAI for transcription
        try:
            import assemblyai as aai
        except ImportError:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return jsonify({
                'error': 'AssemblyAI library not installed. Run: pip install assemblyai',
                'success': False
            }), 500
        
        aai.settings.api_key = ASSEMBLYAI_API_KEY
        
        # Configure for better accuracy
        config = aai.TranscriptionConfig(
            language_code="en",  # Change to "hi" for Hindi
            punctuate=True,
            format_text=True
        )
        
        transcriber = aai.Transcriber(config=config)
        transcript = transcriber.transcribe(temp_path)
        
        # Check for errors
        if transcript.status == aai.TranscriptStatus.error:
            raise Exception(f"Transcription failed: {transcript.error}")
        
        text = transcript.text
        
        # Clean up
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        print(f"✅ Transcribed: {text}")
        
        return jsonify({
            'success': True,
            'text': text,
            'provider': VOICE_PROVIDER,
            'confidence': getattr(transcript, 'confidence', None)
        })
    
    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        
        error_msg = str(e)
        print(f"❌ Error: {error_msg}")
        
        return jsonify({
            'error': f'Error processing audio: {error_msg}',
            'success': False
        }), 500


# ============================================
# 🎤 IMPROVED VOICE COMMAND PARSER
# ============================================

@app.route('/api/parse-voice-command', methods=['POST'])
def parse_voice_command():
    """
    Parse voice text into structured billing data (WITHOUT customer name requirement)
    Accepts: { "text": "add 7 milk at 34 rupees" }
    Returns: { "success": true, "parsed": {...} }
    """
    try:
        text = request.json.get('text', '').lower().strip()
        
        if not text:
            return jsonify({'error': 'No text provided', 'success': False}), 400
        
        print(f"🔍 Parsing: {text}")
        
        result = {
            'items': [],
            'action': None
        }
        
        # Extract items with various patterns
        # Pattern 1: "add 5 rice at 45 rupees"
        # Pattern 2: "5 rice for 45"
        # Pattern 3: "add 5 rice 45 rupees"
        item_patterns = [
            r'^add\s+(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(\w+)\s+at\s+(\d+)\s+rupees\.?$',
            r'(\d+)\s+([a-z\s]+?)\s+(?:at|for)\s+(\d+(?:\.\d+)?)\s*(?:rupees?|rs?|₹)?',
            r'add\s+(\d+)\s+([a-z\s]+?)\s+(\d+(?:\.\d+)?)\s*(?:rupees?|rs?|₹)?',
        ]
        
        items_found = False
        for pattern in item_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                qty = int(match.group(1))
                name = match.group(2).strip().title()
                price = float(match.group(3))
                
                # Validate values
                if qty > 0 and price >= 0:
                    result['items'].append({
                        'name': name,
                        'quantity': qty,
                        'price': price,
                        'total': qty * price
                    })
                    items_found = True
                    result['action'] = 'add_items'
                    print(f"📦 Item: {qty}x {name} @ ₹{price}")
        
        # Check for bill generation commands
        generate_keywords = ['generate', 'finish', 'complete', 'done', 'save bill', 'checkout', 'total']
        if any(word in text for word in generate_keywords):
            result['action'] = 'generate_bill'
            print("💾 Action: Generate bill")
        
        # If no items found, try to provide helpful feedback
        if not items_found and result['action'] != 'generate_bill':
            # Check if numbers exist in the text
            has_numbers = bool(re.search(r'\d+', text))
            if has_numbers:
                result['action'] = 'parse_failed'
                result['suggestion'] = 'Try saying: "add 5 rice at 45 rupees"'
            else:
                result['action'] = 'unclear'
                result['suggestion'] = 'Please specify quantity, item name, and price'
        
        return jsonify({
            'success': True,
            'parsed': result,
            'original': text
        })
    
    except Exception as e:
        print(f"❌ Parse error: {str(e)}")
        return jsonify({
            'error': f'Error parsing command: {str(e)}',
            'success': False
        }), 500


# ============================================
# EXISTING ROUTES
# ============================================

def predict_sales_trend(bills):
    if len(bills) < 7:
        return None
    df = pd.DataFrame(bills)
    df['date'] = pd.to_datetime(df['date'])
    daily_sales = df.groupby(df['date'].dt.date)['total'].sum().reset_index()
    daily_sales.columns = ['date', 'total']
    if len(daily_sales) < 3:
        return None
    daily_sales['day_num'] = range(len(daily_sales))
    X = daily_sales[['day_num']].values
    y = daily_sales['total'].values
    model = LinearRegression()
    model.fit(X, y)
    future_days = np.array([[len(daily_sales) + i] for i in range(7)])
    predictions = model.predict(future_days)
    return {
        'historical': daily_sales['total'].tolist(),
        'predictions': predictions.tolist(),
        'r2_score': model.score(X, y)
    }

def segment_customers(customers):
    if len(customers) < 3:
        return None
    df = pd.DataFrame(customers.values())
    features = df[['totalBills', 'totalAmount', 'pendingAmount']]
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    n_clusters = min(3, len(customers))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['segment'] = kmeans.fit_predict(features_scaled)
    segments = {0: 'High Value', 1: 'Medium Value', 2: 'Low Value'}
    result = []
    for _, row in df.iterrows():
        result.append({
            'name': row['name'],
            'segment': segments.get(row['segment'], 'Unknown'),
            'totalAmount': row['totalAmount']
        })
    return result

def analyze_inventory(inventory, bills):
    if not bills:
        return None
    df_bills = pd.DataFrame(bills)
    df_bills['date'] = pd.to_datetime(df_bills['date'])
    thirty_days_ago = datetime.now() - timedelta(days=30)
    recent_bills = df_bills[df_bills['date'] >= thirty_days_ago]
    item_sales = {}
    for _, bill in recent_bills.iterrows():
        for item in bill['items']:
            item_name = item['name']
            item_sales[item_name] = item_sales.get(item_name, 0) + item['quantity']
    recommendations = []
    for inv_item in inventory:
        name = inv_item['name']
        current_stock = inv_item['stock']
        monthly_sales = item_sales.get(name, 0)
        if monthly_sales > 0:
            days_of_stock = (current_stock / monthly_sales) * 30
            if days_of_stock < 7:
                status = 'Critical - Restock Immediately'
            elif days_of_stock < 15:
                status = 'Low - Restock Soon'
            else:
                status = 'Good'
            recommendations.append({
                'name': name,
                'current_stock': current_stock,
                'monthly_sales': monthly_sales,
                'days_remaining': round(days_of_stock, 1),
                'status': status,
                'recommended_restock': max(0, int(monthly_sales - current_stock))
            })
    return sorted(recommendations, key=lambda x: x['days_remaining'])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/bills', methods=['GET'])
def get_bills():
    data = load_data()
    return jsonify(data['bills'])

@app.route('/api/bills', methods=['POST'])
def create_bill():
    data = load_data()
    bill_data = request.json
    
    # Use "Walk-in Customer" as default if no customer name provided
    customer_name = bill_data.get('customer', '').strip()
    if not customer_name:
        customer_name = f"Walk-in-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    bill_id = f"BILL{str(len(data['bills']) + 1).zfill(3)}"
    bill = {
        'id': bill_id,
        'customer': customer_name,
        'items': bill_data['items'],
        'total': sum(item['total'] for item in bill_data['items']),
        'date': datetime.now().isoformat(),
        'status': 'pending'
    }
    
    # Update inventory
    for bill_item in bill['items']:
        for inv_item in data['inventory']:
            if inv_item['name'].lower() == bill_item['name'].lower():
                inv_item['stock'] = max(0, inv_item['stock'] - bill_item['quantity'])
                break
    
    # Update customer data
    if customer_name not in data['customers']:
        data['customers'][customer_name] = {
            'name': customer_name,
            'phone': '',
            'totalBills': 0,
            'totalAmount': 0,
            'pendingAmount': 0,
            'lastVisit': bill['date']
        }
    
    customer = data['customers'][customer_name]
    customer['totalBills'] += 1
    customer['totalAmount'] += bill['total']
    if bill['status'] == 'pending':
        customer['pendingAmount'] += bill['total']
    customer['lastVisit'] = bill['date']
    
    data['bills'].insert(0, bill)
    save_data(data)
    return jsonify({'success': True, 'bill': bill})

@app.route('/api/bills/<bill_id>/toggle-payment', methods=['POST'])
def toggle_payment(bill_id):
    data = load_data()
    for bill in data['bills']:
        if bill['id'] == bill_id:
            old_status = bill['status']
            bill['status'] = 'paid' if old_status == 'pending' else 'pending'
            customer = data['customers'].get(bill['customer'])
            if customer:
                if old_status == 'pending' and bill['status'] == 'paid':
                    customer['pendingAmount'] -= bill['total']
                elif old_status == 'paid' and bill['status'] == 'pending':
                    customer['pendingAmount'] += bill['total']
            break
    save_data(data)
    return jsonify({'success': True})

@app.route('/api/customers', methods=['GET'])
def get_customers():
    data = load_data()
    return jsonify(list(data['customers'].values()))

@app.route('/api/inventory', methods=['GET'])
def get_inventory():
    data = load_data()
    return jsonify(data['inventory'])

@app.route('/api/inventory', methods=['POST'])
def add_inventory():
    data = load_data()
    item_data = request.json
    new_id = max([item['id'] for item in data['inventory']], default=0) + 1
    new_item = {
        'id': new_id,
        'name': item_data['name'],
        'category': item_data['category'],
        'price': float(item_data['price']),
        'stock': int(item_data['stock'])
    }
    data['inventory'].append(new_item)
    save_data(data)
    return jsonify({'success': True, 'item': new_item})

@app.route('/api/inventory/<int:item_id>/restock', methods=['POST'])
def restock_inventory(item_id):
    data = load_data()
    quantity = request.json.get('quantity', 0)
    for item in data['inventory']:
        if item['id'] == item_id:
            item['stock'] += quantity
            break
    save_data(data)
    return jsonify({'success': True})

@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    data = load_data()
    total_sales = sum(bill['total'] for bill in data['bills'])
    total_bills = len(data['bills'])
    total_customers = len(data['customers'])
    pending_amount = sum(bill['total'] for bill in data['bills'] if bill['status'] == 'pending')
    sales_prediction = predict_sales_trend(data['bills'])
    customer_segments = segment_customers(data['customers'])
    inventory_analysis = analyze_inventory(data['inventory'], data['bills'])
    return jsonify({
        'summary': {
            'total_sales': total_sales,
            'total_bills': total_bills,
            'total_customers': total_customers,
            'pending_amount': pending_amount
        },
        'sales_prediction': sales_prediction,
        'customer_segments': customer_segments,
        'inventory_analysis': inventory_analysis
    })

@app.route('/api/charts/sales-trend', methods=['GET'])
def sales_trend_chart():
    data = load_data()
    if len(data['bills']) < 2:
        return jsonify({'error': 'Not enough data'})
    df = pd.DataFrame(data['bills'])
    df['date'] = pd.to_datetime(df['date'])
    daily_sales = df.groupby(df['date'].dt.date)['total'].sum()
    plt.figure(figsize=(10, 5))
    plt.plot(daily_sales.index, daily_sales.values, marker='o', linewidth=2, color='#667eea')
    plt.title('Daily Sales Trend', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Sales (₹)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    img_base64 = base64.b64encode(buf.getvalue()).decode()
    return jsonify({'image': f'data:image/png;base64,{img_base64}'})

@app.route('/api/charts/category-sales', methods=['GET'])
def category_sales_chart():
    data = load_data()
    if not data['bills']:
        return jsonify({'error': 'Not enough data'})
    category_sales = {}
    for bill in data['bills']:
        for item in bill['items']:
            category = 'Other'
            for inv_item in data['inventory']:
                if inv_item['name'].lower() == item['name'].lower():
                    category = inv_item['category']
                    break
            category_sales[category] = category_sales.get(category, 0) + item['total']
    plt.figure(figsize=(8, 8))
    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#00f2fe']
    plt.pie(category_sales.values(), labels=category_sales.keys(), autopct='%1.1f%%',
            startangle=90, colors=colors[:len(category_sales)])
    plt.title('Sales by Category', fontsize=14, fontweight='bold')
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    img_base64 = base64.b64encode(buf.getvalue()).decode()
    return jsonify({'image': f'data:image/png;base64,{img_base64}'})

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 Shop Voice Application Starting...")
    print("=" * 60)
    print("🌐 Server running at: http://localhost:5000")
    print("💡 Open your browser and navigate to the URL above")
    print("🛑 Press CTRL+C to stop the server")
    print("=" * 60)
    print("\n🎤 Voice API Configuration:")
    print(f"   - Provider: {VOICE_PROVIDER}")
    print(f"   - API Key: {'Configured ✅' if ASSEMBLYAI_API_KEY else 'Missing ❌'}")
    print("\n📡 Available Endpoints:")
    print("   - POST /api/voice-to-text (Upload audio file)")
    print("   - POST /api/parse-voice-command (Process voice text)")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)