from colorama import init
from flask import Flask, render_template, request, jsonify, url_for
import matplotlib
from werkzeug.utils import secure_filename
import pandas as pd
import joblib
import os
import plotly.graph_objs as go
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

matplotlib.use('Agg')

app = Flask(__name__)

# Load the trained model from a pickle file
def load_model(model_path='model/modelfix.pkl'):
    try:
        with open('model/modelfix.pkl', 'rb') as model_file:
            model = joblib.load(model_file)
        return model
    except Exception as e:
        print(f"Error loading the model: {e}")
        raise

# Example function for using the loaded model
def predict_with_model(data, model):
    # Adjust this based on the structure of your input data
    result = model.predict(data)
    return result

def create_scatter_plot(y_test, y_pred, color_attribute):
    # Use plotly graph objects for scatter plot
    scatter = go.Scatter(x=color_attribute, y=y_test, mode='markers', marker=dict(color='blue', opacity=0.7),
                        name='Actual Lead Times')
    scatter_pred = go.Scatter(x=color_attribute, y=y_pred, mode='markers', marker=dict(color='orange', opacity=0.7),
                             name='Predicted Lead Time')

    layout = go.Layout(xaxis=dict(title='Shipping Attribute'), yaxis=dict(title='Lead Time'))

    fig = go.Figure(data=[scatter, scatter_pred], layout=layout)

    plot_path = 'static/scatter_plot.png'
    fig.write_image(plot_path)
    return plot_path

def create_highlighted_line_plot(y_test, y_pred, threshold):
    # Use plotly graph objects for line plot
    line_real = go.Scatter(x=list(range(len(y_test))), y=y_test, mode='lines+markers', name='Actual Lead Time')
    line_pred = go.Scatter(x=list(range(len(y_test))), y=y_pred, mode='lines', name='Predicted Lead Time',
                           line=dict(color='orange'))

    layout = go.Layout(xaxis=dict(title='Data Uji'), yaxis=dict(title='Lead Time'))

    fig = go.Figure(data=[line_real, line_pred], layout=layout)

    # Highlight significant differences
    for i in range(len(y_test)):
        if abs(y_test[i] - y_pred[i]) > threshold:
            fig.add_shape(dict(type='line', x0=i, y0=y_test[i], x1=i, y1=y_pred[i], line=dict(color='orange', width=2)))

    plot_path = 'static/highlighted_line_plot.png'
    fig.write_image(plot_path)
    return plot_path

# Load the model when the application starts
model = load_model()

@app.route('/', methods=['GET'])
def index():
    return render_template('Index.html', logo_url=url_for('static', filename='logo lead time.png'))

# Route untuk halaman Get Started
@app.route('/get_started', methods=['GET'])
def get_started():
    return render_template('getstarted.html')

@app.route('/contact_us', methods=['GET'])
def contact_us():
    return render_template('Penutup.html')

def preprocess_data_for_training(data):
    # Function to preprocess data before training the model
    categorical_cols = ['Shipping carriers', 'Shipping times', 'Shipping costs']  # Add 'Product Category'
    
    # Encode only the categorical columns and concatenate with the original data
    encoded_data = pd.concat([data.drop(categorical_cols, axis=1),
                              pd.get_dummies(data[categorical_cols], drop_first=True)],
                             axis=1)

    return encoded_data

def preprocess_data_for_prediction(data, encoder):
    # Function to preprocess data before making predictions
    categorical_cols = ['Shipping carriers', 'Shipping times', 'Shipping costs']  # Add 'Product Category'
    
    # Encode only the categorical columns and concatenate with the original data
    encoded_data = pd.concat([data.drop(categorical_cols, axis=1),
                              pd.get_dummies(data[categorical_cols], drop_first=True)],
                             axis=1)

    return encoded_data

@app.route('/predict', methods=['GET','POST'])
def predict():
    if request.method == 'POST':
        # Get data from the request
        if 'fileInput' not in request.files:
            return jsonify({'error': 'No file provided'})

        file = request.files['fileInput']
        if file.filename == '':
            return jsonify({'error': 'No selected file'})

        # Save the file
        filename = secure_filename(file.filename)
        file_path = os.path.join('uploads', filename)
        file.save(file_path)

        # Read the CSV file and select relevant columns for prediction
        csv_data = pd.read_csv(file_path)

        # Preprocess the data for training
        processed_train_data = preprocess_data_for_training(csv_data)

        # Now, you can use this processed_train_data with your model
        y_train = processed_train_data['Lead time']

        # Train the model using processed training data
        model.fit(processed_train_data.drop('Lead time', axis=1), y_train)

        # Create an encoder for later use in prediction
        encoder = OneHotEncoder(drop='first')
        encoder.fit(processed_train_data[['Shipping carriers', 'Shipping times', 'Shipping costs']])

        # Preprocess the data for prediction
        processed_test_data = preprocess_data_for_prediction(csv_data, encoder)

        # Now, you can use this processed_test_data with your trained model
        # Make sure the features used for training and prediction are the same
        common_features = processed_train_data.drop('Lead time', axis=1).columns
        processed_test_data = processed_test_data[common_features]

        y_pred = predict_with_model(processed_test_data, model)

        # Define color attribute for scatter plot (using 'Number of products sold' for demonstration)
        color_attribute = csv_data['Number of products sold']

        # Create scatter plot and get the file path
        scatter_plot_path = create_scatter_plot(y_train, y_pred, color_attribute)

        # Create highlighted line plot and get the file path
        threshold = 0.1
        highlighted_line_plot_path = create_highlighted_line_plot(y_train, y_pred, threshold)

        # Display success message
        upload_status = 'Data berhasil diupload.'
        return render_template('Halaman layanan Utama.html', upload_status=upload_status,
                               scatter_plot_path=scatter_plot_path, highlighted_line_plot_path=highlighted_line_plot_path)

    # Handle GET request (render form, etc.)
    return render_template('Halaman layanan Utama.html')

if __name__ == '__main__':
        app.run(debug=True, threaded=True)