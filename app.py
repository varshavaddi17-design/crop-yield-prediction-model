import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import matplotlib.pyplot as plt
import seaborn as sns
# from sklearn.metrics import classification_report, confusion_matrix
# import plotly.express as px
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_mysqldb import MySQL
import secrets
from werkzeug.utils import secure_filename
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)

# Generate a secret key
app.secret_key = secrets.token_hex(16)

# MySQL configurations
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''
app.config['MYSQL_DB'] = 'crop_classification'
app.config['MYSQL_CURSORCLASS'] = 'DictCursor'

mysql = MySQL(app)

# Image upload configurations
UPLOAD_FOLDER = 'static/images/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Data paths and model setup
root_path = 'DATASET\Agricultural-crops'
class_names = sorted(os.listdir(root_path))
CLASS_NAMES = class_names  # For Flask app
n_classes = len(class_names)
img_size = 224

# Create MobileNet model (from your original code)
def create_mobilenet_model():
    # Base model
    base_model = keras.applications.MobileNet(
        include_top=False,
        weights='imagenet',
        input_shape=(img_size, img_size, 3),
        pooling=None
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Custom head
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    # Create model
    model = keras.Model(inputs, outputs)
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Load or train the MobileNet model
model = create_mobilenet_model()
# You might want to load a pre-trained model here instead:
model = tf.keras.models.load_model('saved_models\MobileNet_best.h5')

# Custom CSS classes for prediction confidence
CONFIDENCE_CLASSES = {
    'high': 'text-success',
    'medium': 'text-warning',
    'low': 'text-danger'
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(image_path):
    # Load and preprocess the image
    img = load_img(image_path, target_size=(img_size, img_size))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize like in training
    
    # Make prediction
    predictions = model.predict(img_array)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class = CLASS_NAMES[predicted_class_idx]
    confidence = float(predictions[0][predicted_class_idx])
    
    return predicted_class, confidence

def get_confidence_class(confidence):
    if confidence > 0.75:
        return CONFIDENCE_CLASSES['high']
    elif confidence > 0.5:
        return CONFIDENCE_CLASSES['medium']
    else:
        return CONFIDENCE_CLASSES['low']

# Flask routes (from your Flask code)
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        mobile = request.form['mobile']
        
        if password != confirm_password:
            flash('Passwords do not match!', 'danger')
            return redirect(url_for('register'))
        
        cur = mysql.connection.cursor()
        cur.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cur.fetchone()
        
        if user:
            flash('Email already registered!', 'danger')
            return redirect(url_for('register'))
        
        cur.execute(
            "INSERT INTO users (name, email, password, mobile) VALUES (%s, %s, %s, %s)",
            (name, email, password, mobile)
        )
        mysql.connection.commit()
        cur.close()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        cur = mysql.connection.cursor()
        cur.execute("SELECT * FROM users WHERE email = %s AND password = %s", (email, password))
        user = cur.fetchone()
        cur.close()
        
        if user:
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password!', 'danger')
            return redirect(url_for('login'))
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please login to access the dashboard.', 'warning')
        return redirect(url_for('login'))
    
    cur = mysql.connection.cursor()
    cur.execute(
        "SELECT * FROM predictions WHERE user_id = %s ORDER BY prediction_date DESC LIMIT 5",
        (session['user_id'],))
    recent_predictions = cur.fetchall()
    cur.close()
    
    return render_template('dashboard.html', predictions=recent_predictions)

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if 'user_id' not in session:
        flash('Please login to make predictions.', 'warning')
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = secure_filename(f"{session['user_id']}_{timestamp}_{file.filename}")
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                predicted_class, confidence = predict_image(filepath)
                confidence_percent = round(confidence * 100, 2)
                confidence_class = get_confidence_class(confidence)
                
                cur = mysql.connection.cursor()
                cur.execute(
                    "INSERT INTO predictions (user_id, image_path, predicted_class, confidence) VALUES (%s, %s, %s, %s)",
                    (session['user_id'], filename, predicted_class, confidence)
                )
                mysql.connection.commit()
                cur.close()
                
                fun_facts = {
                'almond': "Almonds are not true nuts but rather seeds of the almond fruit. Interestingly, it takes about 1.1 gallons of water to grow a single almond! Almond trees are completely dependent on honeybees for pollination.",
    'banana': "Bananas are berries botanically, while strawberries aren't! The banana plant is the world's largest herb. The strings on bananas are called 'phloem bundles' that distribute nutrients throughout the fruit.",
    'cardamom': "Cardamom is the world's third-most expensive spice, after saffron and vanilla. It's called the 'Queen of Spices' in India. Ancient Egyptians used cardamom for perfumes and medicines, and even chewed it to whiten their teeth.",
    'Cherry': "Cherries are part of the rose family. The average cherry tree produces about 7,000 cherries annually. Washington state grows more than half of the cherries produced in the United States.",
    'chilli': "The heat of chili peppers is measured in Scoville Heat Units. The spiciness is actually a defense mechanism against mammals. Birds don't feel the heat and help spread the seeds. Chili peppers are rich in Vitamin C - more than oranges!",
    'clove': "Cloves are the dried flower buds of an evergreen tree. Indonesia produces about 80% of the world's cloves. Historically, cloves were worth their weight in gold in Europe. They contain eugenol which is a natural anesthetic.",
    'coconut': "Coconuts can float thousands of miles in the ocean and still germinate. Every part of the coconut palm is useful - earning it the name 'Tree of Life'. Coconut water can be used as emergency IV fluid as it's sterile and has the right pH balance.",
    'Coffee-plant': "Coffee beans are actually seeds inside bright red berries called coffee cherries. It takes about 42 coffee beans to make an espresso. Brazil produces about one-third of the world's coffee supply.",
    'cotton': "A single bale of cotton can produce 1,217 men's t-shirts or 313,600 $100 bills (US currency paper contains cotton). Cotton is naturally flame resistant - it doesn't melt or drip like synthetic fibers.",
    'Cucumber': "Cucumbers are 96% water, making them one of the most hydrating foods. They're actually fruits, not vegetables. The world record for the longest cucumber is 1.19 meters (3 feet 11 inches)!",
    'Fox_nut(Makhana)': "Fox nuts, or Makhana, are seeds of the Euryale ferox plant that grows in ponds. They're considered a 'superfood' in Ayurveda. In ancient times, they were called 'Chinese popcorn' and were reserved for royalty in China.",
    'gram': "Chickpeas (gram) are one of the earliest cultivated legumes - evidence of their use dates back 7,500 years! They're packed with protein and fiber. India produces about 70% of the world's chickpeas.",
    'jowar': "Jowar (sorghum) is a drought-resistant crop that can grow where other grains fail. It's naturally gluten-free and rich in antioxidants. Some varieties can reach up to 6 meters (20 feet) tall!",
    'jute': "Jute is called the 'Golden Fiber' and is one of the most affordable natural fibers. When burned, it doesn't produce toxic gases. A jute plant can grow 10-12 feet tall in just 4-6 months!",
    'Lemon': "Lemons are technically berries. A single lemon tree can produce up to 600 pounds of lemons annually. California and Arizona produce most of America's lemons. Lemon juice can be used as invisible ink!",
    'maize': "Corn (maize) has one ear per stalk, except for a rare mutation that can produce up to seven ears! There are about 800 kernels in 16 rows on each ear of corn. Corn is grown on every continent except Antarctica.",
    'mustard-oil': "Mustard plants can grow up to 10 feet tall! The oil has natural antibacterial properties. In ancient Greece, mustard was considered a medicinal plant before becoming a food ingredient.",
    'Olive-tree': "Olive trees can live for over 1,000 years! They're evergreen and can survive droughts. It takes about 15 years for an olive tree to reach full production. Green and black olives come from the same tree - just harvested at different times.",
    'papaya': "Papaya seeds are edible and taste like peppercorns. The tree can bear fruit within a year of planting. Papain from papaya is used in meat tenderizers and chewing gum. A single papaya tree can produce up to 100 fruits annually.",
    'Pearl_millet(bajra)': "Pearl millet (bajra) can grow in temperatures up to 46°C (115°F) and in poor soil conditions. It's highly drought-resistant. Some varieties mature in just 60 days. It's a staple food in arid regions of Africa and India.",
    'pineapple': "Pineapples take about 18-20 months to produce a single fruit! They're actually a collection of berries that have fused together. Pineapple plants only produce one fruit at a time. The top of a pineapple can be replanted to grow a new plant.",
    'rice': "There are over 40,000 varieties of cultivated rice! Rice paddies produce about 10% of global methane emissions. All white rice starts as brown rice - the outer bran layer is removed to make it white. Rice is the staple food for over half the world's population.",
    'soyabean': "Soybeans are about 18% oil and 38% protein. They're used to make everything from tofu to biodiesel. The US grows about 35% of the world's soybeans. Soybeans can fix nitrogen in soil, reducing the need for fertilizers.",
    'sugarcane': "Sugarcane is a type of grass that can grow up to 6 meters (20 feet) tall! Brazil is the world's largest producer. It takes about 7-8 months to mature. A single acre of sugarcane can produce about 30,000 stalks.",
    'sunflower': "Sunflowers follow the sun in a behavior called heliotropism. A single sunflower can contain up to 2,000 seeds! They're native to North America and were domesticated around 1000 BC. Sunflowers can help clean radioactive soil.",
    'tea': "All tea (black, green, white, oolong) comes from the same plant - Camellia sinensis. The difference is in processing. Tea is the second most consumed beverage in the world after water. The most expensive tea can cost $1,500 per pound!",
    'Tobacco-plant': "Tobacco plants can grow up to 2 meters (6 feet) tall. A single plant can produce up to a million seeds! Nicotine in tobacco acts as a natural insecticide. The plant is native to the Americas and was used ceremonially by indigenous peoples.",
    'tomato': "Tomatoes are technically fruits but were legally declared vegetables in the US in 1893. There are over 10,000 varieties! The heaviest tomato on record weighed 3.51 kg (7 lb 12 oz). Tomatoes were once thought to be poisonous in Europe.",
    'vigna-radiati(Mung)': "Mung beans are incredibly fast-growing, sprouting in just 24 hours! They're packed with protein and antioxidants. When sprouted, their vitamin C content increases by 60%. They've been cultivated in India for over 4,000 years.",
    'wheat': "A single grain of wheat can produce over 20,000 grains in just one year! Wheat is grown on more land area than any other food crop. It's estimated that wheat provides about 20% of the world's caloric intake. The straw from wheat is used in everything from bricks to hats."
                }
                fun_fact = fun_facts.get(predicted_class, "Interesting crop! Did you know agriculture is one of the oldest human practices?")
                
                return render_template('prediction.html', 
                                    prediction_made=True,
                                    image_path=filename,
                                    predicted_class=predicted_class,
                                    confidence=confidence_percent,
                                    confidence_class=confidence_class,
                                    fun_fact=fun_fact)
            
            except Exception as e:
                flash(f'Error during prediction: {str(e)}', 'danger')
                return redirect(request.url)
        
        else:
            flash('Allowed file types are png, jpg, jpeg', 'danger')
            return redirect(request.url)
    
    return render_template('prediction.html', prediction_made=False)

if __name__ == '__main__':
   

    
   # Run the Flask app
    app.run(debug=True)
    
