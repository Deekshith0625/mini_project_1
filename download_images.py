import simple_image_download.simple_image_download as simp

response = simp.simple_image_download()

# Download GOOD images
response.download("high quality photography", 300)

# Download BAD images
response.download("blurry low quality photos", 300)