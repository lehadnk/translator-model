import io
import os

from minio import Minio


class MinioStorage:
    def __init__(self):
        self.client = Minio(
            os.environ["MINIO_ENDPOINT"],
            access_key=os.environ["MINIO_ACCESS_KEY"],
            secret_key=os.environ["MINIO_SECRET_KEY"],
            secure=True,
        )

    def download(self, bucket: str, key: str, path: str):
        self.client.fget_object(bucket, key, path)

    def put_file(self, bucket: str, key: str, file_path: str):
        self.client.fput_object(
            bucket_name=bucket,
            object_name=key,
            file_path=file_path,
        )

    def put_bytes(self, bucket: str, key: str, data: bytes):
        self.client.put_object(
            bucket_name=bucket,
            object_name=key,
            data=io.BytesIO(data),
            length=len(data),
        )
