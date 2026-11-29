import streamlit as st
from deepface import DeepFace
from PIL import Image
import tempfile
import os 
import numpy as np 
st.title("Ai Face Verification")

st.write("Upload two images to compare faces.")


img1 = st.file_uploader("Upload First face",type=["jpg","png","jpeg"],key=1)
img2 = st.file_uploader("Upload First face",type=["jpg","png","jpeg"],key=2)

image1 = Image.open(img1)
image1_array1 = np.array(image1)

image2 = Image.open(img2)
image2_array2 = np.array(image2)
if img1 and img2:
    col1,col2= st.columns(2)
    with col1:
        st.image(img1,caption="Image 1")
        
    with col2:
        st.image(img2,caption="Image 2")
        
    if st.button("Verify faces"):
        path1 = None
        path2 = None
        
        try:
            with tempfile.NamedTemporaryFile(suffix="jpg",delete=False) as f:
                f.write(img1.getvalue())
                path1=f.name
            with tempfile.NamedTemporaryFile(suffix="jpg",delete=False) as f:
                            f.write(img2.getvalue())
                            path2=f.name
                            
            result = DeepFace.verify(img1_path=image1_array1,img2_path=image2_array2,model_name="Facenet",detector_backend="opencv",enforce_detection=True)
            
            st.subheader("Verfication Result")
            
            if result["verified"]:
                st.success("Face Match!")
            else:
                st.error("Faces do not match")
        except Exception as e:
            st.error(f"error:{e}")
        finally:
            for path in [path1,path2]:
                if path and os.path.exists(path):
                    os.remove(path)