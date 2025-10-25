import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime

# Load model
@st.cache_resource
def load_model():
    with open('regression_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

model = load_model()

st.title("🏠 Smart Rent Price Prediction")

# --- Input Form ---
with st.form(key='rental_form'):
    activation_date = st.date_input("Activation Date", value=datetime.today())
    latitude = st.number_input("Latitude", value=12.93, format="%.6f")
    longitude = st.number_input("Longitude", value=77.67, format="%.6f")
    
    type_ = st.selectbox("Type", ['BHK1','BHK2','BHK3','BHK4','BHK4PLUS','RK1','PENTHOUSE'])
    lease_type = st.selectbox("Lease Type", ['ANYONE','FAMILY','BACHELOR','COMPANY'])
    furnishing = st.selectbox("Furnishing", ['SEMI_FURNISHED','FULLY_FURNISHED','NOT_FURNISHED'])
    facing = st.selectbox("Facing", ['N','E','W','S','NE','NW','SE','SW'])
    building_type = st.selectbox("Building Type", ['AP','IH','IF','GC'])
    water_supply = st.selectbox("Water Supply", ['CORP_BORE','CORPORATION','BOREWELL'])
    parking = st.selectbox("Parking", ['NONE','TWO_WHEELER','FOUR_WHEELER','BOTH'])
    
    property_size = st.number_input("Property Size (sq ft)", min_value=100, value=1400)
    property_age = st.number_input("Property Age (years)", min_value=0, value=4)
    bathroom = st.number_input("Bathrooms", min_value=1, value=2)
    cup_board = st.number_input("Cupboards", min_value=0, value=2)
    floor = st.number_input("Floor", min_value=0, value=3)
    total_floor = st.number_input("Total Floors", min_value=1, value=4)
    balconies = st.number_input("Balconies", min_value=0, value=2)
    negotiable = st.checkbox("Negotiable", value=True)
    
    st.subheader("Amenities")
    amenities_list = ['LIFT','GYM','INTERNET','AC','CLUB','INTERCOM','POOL','CPA','FS','SERVANT',
                      'SECURITY','SC','GP','PARK','RWH','STP','HK','PB','VP']
    
    amenities_dict = {a.lower(): 1 if st.checkbox(a, value=False) else 0 for a in amenities_list}
    
    submit = st.form_submit_button("Predict Rental Price")

# --- When Submit ---
if submit:
    # Extract date parts
    activation_day = activation_date.day
    activation_month = activation_date.month
    activation_year = activation_date.year
    
    # Convert categorical strings to numeric (same as training)
    type_map = {'RK1':0, 'BHK1':1, 'BHK2':2, 'BHK3':3, 'BHK4':4, 'BHK4PLUS':5, 'PENTHOUSE':6}
    facing_map = {'N':1, 'E':2, 'W':3, 'S':4, 'NE':5, 'NW':6, 'SE':7, 'SW':8}
    lease_map = {'BACHELOR':1, 'FAMILY':2, 'COMPANY':3, 'ANYONE':4}
    furnishing_map = {'NOT_FURNISHED':0, 'SEMI_FURNISHED':1, 'FULLY_FURNISHED':2}
    parking_map = {'NONE':0, 'TWO_WHEELER':1, 'FOUR_WHEELER':2, 'BOTH':3}
    water_map = {'CORPORATION':1, 'CORP_BORE':2, 'BOREWELL':3}
    building_map = {'AP':1, 'IH':2, 'IF':3, 'GC':4}
    
    # Apply encodings
    user_data = {
        'activation_day': activation_day,
        'activation_month': activation_month,
        'activation_year': activation_year,
        'latitude': latitude,
        'longitude': longitude,
        'type': type_map.get(type_, 0),
        'lease_type': lease_map.get(lease_type, 0),
        'property_size': property_size,
        'property_age': property_age,
        'furnishing': furnishing_map.get(furnishing, 0),
        'facing': facing_map.get(facing, 0),
        'floor': floor,
        'total_floor': total_floor,
        'building_type': building_map.get(building_type, 0),
        'water_supply': water_map.get(water_supply, 0),
        'negotiable': 1 if negotiable else 0,
        'cup_board': cup_board,
        'balconies': balconies,
        'parking': parking_map.get(parking, 0),
        'bathroom': bathroom
    }

    # Add amenities and compute total
    user_data.update(amenities_dict)
    user_data['no_of_amenities'] = sum(amenities_dict.values())

    # Create dataframe in correct order
    columns = ['activation_day','activation_month','activation_year','latitude','longitude','type','lease_type',
               'property_size','property_age','furnishing','facing','floor','total_floor','building_type',
               'water_supply','negotiable','cup_board','balconies','parking','bathroom','gym','lift',
               'swimming_pool','internet','ac','club','intercom','cpa','fs','servant','security','sc','gp',
               'park','rwh','stp','hk','pb','vp','no_of_amenities']

    user_df = pd.DataFrame([[user_data.get(col, 0) for col in columns]], columns=columns)

    # Predict
    prediction = model.predict(user_df)[0]
    st.success(f"🏡 Predicted Rental Price: ₹{prediction:,.2f}")
