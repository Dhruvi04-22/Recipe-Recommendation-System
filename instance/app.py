from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash # FOR LOCAL AUTH
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import json  

# --- Flask App & DB Configuration ---
app = Flask(__name__)
# CRITICAL: Flask uses this for session management
app.secret_key = 'your_super_secret_key_for_sessions' 

# Configure SQLite database (a file named 'recipes.db' will be created)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///recipes.db' 
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# --- Database Model for Users (Non-Firebase) ---
class User(db.Model):
    __tablename__ = 'users' 
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False) # Stores the HASHED password

    def set_password(self, password):
        # Generates a strong, secure hash
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        # Compares the provided password with the stored hash
        return check_password_hash(self.password_hash, password)

# This ensures the database file and tables exist when the app starts
@app.before_request
def create_tables():
    with app.app_context():
        db.create_all()

# Absolute path example
data = pd.read_csv("recipe_final (1).csv")
data['id'] = data.index

# Preprocess Ingredients
vectorizer = TfidfVectorizer()
X_ingredients = vectorizer.fit_transform(data['ingredients_list'])

# Normalize Numerical Features
scaler = StandardScaler()
X_numerical = scaler.fit_transform(data[['calories', 'fat', 'carbohydrates', 'protein', 'cholesterol', 'sodium', 'fiber']])

# Combine Features
X_combined = np.hstack([X_numerical, X_ingredients.toarray()])

# Train KNN Model
knn = NearestNeighbors(n_neighbors=3, metric='euclidean')
knn.fit(X_combined)

def recommend_recipes(input_features):
    input_features_scaled = scaler.transform([input_features[:7]])
    input_ingredients_transformed = vectorizer.transform([input_features[7]])
    input_combined = np.hstack([input_features_scaled, input_ingredients_transformed.toarray()])
    distances, indices = knn.kneighbors(input_combined)
    recommendations = data.iloc[indices[0]]
    return recommendations[['id', 'recipe_name', 'ingredients_list', 'image_url']].head(5)

# Function to truncate product name
def truncate(text, length):
    if len(text) > length:
        return text[:length] + "..."
    else:
        return text

# --- Routing Logic ---

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        # 1. Validation: Check if user or email already exists
        if User.query.filter_by(username=username).first() or \
           User.query.filter_by(email=email).first():
            flash('Username or Email already registered!', 'danger')
            return redirect(url_for('register'))

        # 2. Create User and Hash Password
        new_user = User(username=username, email=email)
        new_user.set_password(password) # This hashes the password securely

        # 3. Store in DB
        try:
            db.session.add(new_user)
            db.session.commit()
            flash(f'Registration successful for {username}! Please log in.', 'success')
            return redirect(url_for('login'))

        except Exception as e:
            db.session.rollback()
            flash(f"An error occurred during registration. Please try again. ({e})", 'danger')
            return redirect(url_for('register'))

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # Use 'username' for logging in, as it's the unique identifier for display
        username = request.form.get('username')
        password = request.form.get('password')

        # 1. Retrieve the user from the database by username
        user = User.query.filter_by(username=username).first()

        # 2. Verify existence and password using the secure check_password method
        if user is None or not user.check_password(password):
            flash("Invalid username or password. Please try again.", 'danger')
            return redirect(url_for('login'))
        
        # 3. Successful login: Establish a session by storing the user's ID
        session['user_id'] = user.id
        session['username'] = user.username # Store username for easy display
        
        flash(f'Welcome back, {user.username}!', 'success')
        return redirect(url_for('index'))
  
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    flash("Logged out successfully.", "info")
    return redirect(url_for('login'))


@app.route('/recommend', methods=['GET','POST'])
def recommend():

    if request.method == 'POST':
    # Extract form values
        calories = float(request.form['calories'])
        fat = float(request.form['fat'])
        carbohydrates = float(request.form['carbohydrates'])
        protein = float(request.form['protein'])
        cholesterol = float(request.form['cholesterol'])
        sodium = float(request.form['sodium'])
        fiber = float(request.form['fiber'])
        ingredients = request.form['ingredients']

        # Combine into a single list or pass to your model
        input_features = [calories, fat, carbohydrates, protein, cholesterol, sodium, fiber, ingredients]
        recommendations = recommend_recipes(input_features)

        # store in session
        session['recommendations'] = recommendations.to_dict(orient='records')

        return render_template('results.html', recommendations=recommendations.to_dict(orient='records'),truncate=truncate)
    
     # If method is GET
    if 'recommendations' in session:
        return render_template('results.html', recommendations=session['recommendations'], truncate=truncate)
    else:
        return redirect(url_for('index'))  # fallback

@app.route('/recipe/<int:recipe_id>')
def recipe_detail(recipe_id):
    recipe = data.loc[data['id'] == recipe_id].iloc[0]  # Get the recipe row
    return render_template('recipe_detail.html', recipe=recipe)

if __name__ == '__main__':
    # Ensure tables are created when running the app for the first time
    with app.app_context():
        db.create_all()
    app.run(debug=True)