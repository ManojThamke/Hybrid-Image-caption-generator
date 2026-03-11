from google.cloud import vision

# Initialize client
client = vision.ImageAnnotatorClient()

def detect_objects(image_bytes):

    image = vision.Image(content=image_bytes)

    response = client.label_detection(image=image)

    labels = []

    for label in response.label_annotations:
        labels.append(label.description)

    return labels