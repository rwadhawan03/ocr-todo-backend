import firebase_admin
from firebase_admin import credentials
from firebase_admin import firestore
import uuid 

# Initialize Firebase Admin
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred)

# Get a Firestore client
db = firestore.client()

task_data = {
    'id': str(uuid.uuid1().int),
    'name': 'Sample Task',
    'completed': False
}

# Add a new document
_, doc_ref = db.collection("todoStorage").add(task_data)

print(f"New document created with ID: {doc_ref.id}")



# Get a reference to the collection
# collection_ref = db.collection("todoStorage")

# # Fetch all documents in the collection
# docs = collection_ref.get()

# # Iterate over each document and print its content
# for doc in docs:
#     print(f"Document ID: {doc.id}, Document Data: {doc.to_dict()}")
