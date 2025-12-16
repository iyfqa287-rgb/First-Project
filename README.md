Problem Statement:

  Most Fire Monitoring Systems such as MODIS and VIIRS provide 1 pixel for a 1 km by 1 km and a 375m by 375m area respectively.
    so if a fire occurrs within this area for exampple, in a 1km by 1km grid it will provide mid point of diagonal of this 1km by 1km square not the 
    actual fire point or the specific area that is appears highly prone to fire.
    i do not know which method can give the exact fire point, but i do know some things we can use to detemine the areas that look highly prone to fire.
   

 Satellite Selection:

   These Monitoring Systems cannot provide high resolution bands to find this area so we need to use other satellite systems that 
      can provide high resolution bands. There are many satellite like Sentinel-1, Sentinel-2 etc.
       In this project, I have used Sentinel-2.beacuse it uses optical sensor(it means measures sunlight reflected from th Earth) instead of radar. There are many cases in which radar works better, such as when there is cloud cover, smoke etc
      but i think i used Sentinel-2 because it shows surface details more clearly. This helps model to understand where fire can possibly reach and where it cannot.

Model Selction and Pretraining:

   After choosing Sentinel-2, the next step was to decide how to build the prediction model. Training a deep model from scratch is not a good idea because of limited data and limited GPU resources, especially when using free Google Colab hours.
      Mean and variance normalization are important for stable training, as discussed in the Bengio et al. (2008) paper. I found a PyTorch library called TorchGeo, which provides pretrained models trained on satellite data such as Sentinel-2 and Landsat.
      These models can directly take raw satellite bands as input. For this project, i used a ResNet-50 pretrained model.

Understanding Sentinel-2 Bands:
   I have limited knowledge about satellite bands, so i learned about them using Youtube lectures and ChatGPT.
   Sentinl-2 provides multispectral bands, each captuuring different surface information.
    
  1. B1 -> Coastal Aerosol (60m):
     Use: Atmospheric correction, aerosol and haze detection
     Low: Clear atmosphere
     High: High aerosol / haze concentration
  
  2. B2 -> Blue (10m):
     Use: True-color imagery, water bodies, haze-sensitive
     Low: Vegetation or bare land
     High: Smoke, haze, water, clouds
  
  3. B3 -> Green (10m):
     Use: Vegetation vigor, biomass, canopy reflectance
     Low: Sparse or stressed vegetation
     High: Healthy, dense vegetation
  
  4. B4 -> Red (10m):
     Use: Chlorophyll absorption, vegetation health
     Low: Healthy vegetation
     High: Bare soil, burned or dead vegetation
  
  5. B5 -> Red Edge 1 (20m):
     Use: Early vegetation stress detection
     Low: Vegetation stress
     High: Healthy growing vegetation
  
  6. B6 -> Red Edge 2 (20m):
     Use: Vegetation canopy structure
     Low: Weak or damaged canopy
     High: Dense vegetation structure
  
  7. B7 -> Red Edge 3 (20m):
     Use: Biomass estimation, vegetation classification
     Low: Low biomass
     High: High biomass vegetation
  
  8. B8 -> Near Infrared (NIR) (10m):
     Use: Leaf structure, vegetation health
     Low: Burned areas, water, dead vegetation
     High: Healthy vegetation
  
  9. B8A -> Narrow NIR (20m):
     Use: Refined vegetation indices
     Low: Vegetation stress
     High: Strong vegetation signal
  
  10. B9 -> Water Vapor (60m):
      Use: Atmospheric water vapor correction
      Low: Dry atmosphere
      High: High atmospheric moisture
  
  11. B10 -> Cirrus (60m):
      Use: High-altitude cloud detection
      Low: Clear sky
      High: Cirrus clouds present
  
  12. B11 -> SWIR-1 (20m):
      Use: Vegetation and soil moisture, dryness
      Low: Moist vegetation or soil
      High: Dry soil, burned areas
  
  13. B12 -> SWIR-2 (20m):
      Use: Burn scars, fire damage mapping
      Low: Wet or healthy vegetation
      High: Severe burn scars, ash, fire damage


Band Selction for the Model:

from all sentinel-2 bands, I chose three bands as input for my model:
 1. Green band(B3) to represent the amount of live vegetation before fire
 2. Red band(B4) to represent dead or non-usable vegetation
 3. NIR band(B8) to represent leaf sturcture and water content, which helps assess fire risk before ignition
All these bands provide amount, how moisture in vegetation and non-vegetation area


Target Output:

  The target output of the segementation model is the difference between post-fire and pre-fire NBR(dNBR).
  and NBR stands for Normalized Burn Ratio
      NBR = (B8 - B12) / (B8 + B12)
  
  
  he intuition behind NBR is that B8 (NIR) represents healthy vegetation with moisture, while B12 (SWIR-2)
  represents burned areas. If B8 is high, the NBR value is close to +1. If the surface is neutral, NBR is close to 0. 
  If B12 is high, NBR becomes close to −1.
  The intuition behind dNBR is that when we subtract pre-fire NBR from post-fire NBR, healthy vegetation pixels cancel 
  out, while burned pixels get emphasized. Using a threshold, pixels can be labeled as fire or background.



Class Design and Loss Consideration:

  Although we can choose three classes (background, moderate fire, high fire) I used only two classes: fire and background. 
  This is because the dataset is small and highly imbalanced toward background pixels. In this situation, even focal loss becomes less effective.


Data Preparation:

 for selecting fire location i took help from MODIS fire data from FIRMS. I have used only MODIS satellite data 
 first i filtered this download csv data from Firms i used confidence >= 85 to filter  the data then this data went through another filter algo 
 it was applied because If fire continues for many days, it becomes difficult to obtain clear Sentinel-2 images.
 This is an assumption made to obtain a cleaner representation of fire-prone areas.
 


Sentinel-2 Data Extraction:

  After selecting coordinates, i passed them through another algo to download Sentinel-2 data. I used 8 days before
    the fire as pre bands and 8 days after the fire as post band for SWIR2, so that dNBR captures burned areas rather than recovering
    vegetation. Cloud pixels were masked.
    

Spatial Handling:

  MODIS use a 1km by 1km grid, and the reported fire point can be up to 2 km away from the actula fire point location. To handle this,
  i had to use 2.24km by 2.24km region around the each fire point and resize it to 480 by 480 pixels, which matches the input size of pretrained model.


Results and Observations:
    The model accuracy ranges from around 50% to 70%. The IoU is high for the background class but low for the fire class. The confusion matrix also shows 
    this class imbalance, indicating that the model struggles to correctly segment fire pixels.
    
    
      
  
      

