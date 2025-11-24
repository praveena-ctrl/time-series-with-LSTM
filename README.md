# time-series-with-LSTM
This project presents a high-performance LSTM-based deep learning model designed to forecast future temperature trends using the Jena Climate dataset. By leveraging the strength of Long Short-Term Memory networks, the model captures long-range temporal dependencies, learns complex climate patterns, and delivers highly accurate next-step prediction.

The workflow includes:
Loading and preprocessing the Jena Climate dataset
Downsampling the data (taking every 6th row)
Creating windowed sequences for supervised learning
Splitting data into training, validation, and test sets
Building an LSTM model
Training with checkpointing to save the best model
Evaluating predictions visually on train/val/test sets

Dataset

Source: Jena Climate (2009–2016) dataset
File used: jena_climate_2009_2016.csv.zip
The project extracts and uses only the temperature column:
T (degC)
Features & Techniques Used
Data Processing
Convert timestamp into DateTimeIndex

Downsample dataset using:
df = df[5::6]

Extract temperature series:
temp = df['T (degC)']
Windowing Function
A custom helper that converts time series into sliding windows:
def df_to_x_y(df, window_size=5):
    ...

This generates input sequences of shape:
(window_size, 1)
and the corresponding next-step target value.

Model Architecture
A simple yet effective LSTM-based regression model:
Input: (5, 1)
↓
LSTM (64 units)
↓
Dense (8 units, ReLU)
↓
Dense (1 unit, Linear)

Compile & Train
Loss: Mean Squared Error
Optimizer: Adam (lr=0.0001)
Metric: Root Mean Squared Error
Callback: ModelCheckpoint (saves best model)

Results & Visualization
The script generates prediction plots for:
Training set
Validation set
Test set
Each plot visually compares the model's predicted temperatures vs. actual temperature values.

Example:
plt.plot(val_results['val prediction'][:100])
plt.plot(val_results['Actuals'][:100])
These visualizations help assess model accuracy and generalization performance.

How to Run
1. Install Dependencies
pip install tensorflow pandas numpy matplotlib statsmodels
2. Place dataset in project directory

Ensure:
jena_climate_2009_2016.csv.zip
is located in the root folder.
3. Run the script
python lstm_time_series_forecasting.py

File Structure
├── lstm_time_series_forecasting.py
├── jena_climate_2009_2016.csv.zip
└── model1.keras     # Saved best-performing LSTM model

Future Improvements
Add multi-step forecasting (predict more than 1 future time point)
Use additional features (humidity, pressure, wind speed)
Add normalization / standardization
Replace simple LSTM with stacked LSTM or GRU layers
Hyperparameter tuning using Keras Tuner

Conclusion
This project provides a complete pipeline for time series forecasting using LSTM networks, covering preprocessing, modeling, training, evaluation, and visualization. It's a great foundation for building more advanced forecasting systems.
