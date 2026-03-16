import struct

def extend_idx3_ubyte(input_file_path, output_file_path, new_data_arrays):
    with open(input_file_path, 'rb') as f:
        magic_number = struct.unpack('>I', f.read(4))[0]   # should be 2051 for images
        num_images = struct.unpack('>I', f.read(4))[0]
        num_rows = struct.unpack('>I', f.read(4))[0]
        num_cols = struct.unpack('>I', f.read(4))[0]

        existing_data = f.read()

    # Each image must be rows*cols bytes long
    image_size = num_rows * num_cols
    for arr in new_data_arrays:
        if len(arr) != image_size:
            raise ValueError(f"New image has {len(arr)} bytes, expected {image_size}")

    # Update number of images
    num_images += len(new_data_arrays)

    # Rebuild header
    header_bytes = struct.pack('>IIII', magic_number, num_images, num_rows, num_cols)

    # Combine
    combined_data = existing_data + b''.join(new_data_arrays)

    with open(output_file_path, 'wb') as f:
        f.write(header_bytes)
        f.write(combined_data)

    print(f"Extended IDX3 file saved to {output_file_path}")


with open(r"C:\Users\guydu\OneDrive\שולחן העבודה\ai project\data\MNIST\raw\t10k-images-idx3-ubyte", "rb") as f:
    f.read(16)  # skip header
    first_image = f.read(28*28)


extend_idx3_ubyte(
    r"C:\Users\guydu\OneDrive\שולחן העבודה\ai project\data\MNIST\raw\t10k-images-idx3-ubyte",
    r"C:\Users\guydu\OneDrive\שולחן העבודה\ai project\data\MNIST\raw\t10k-images-extended-idx3-ubyte",
    [first_image]
)
