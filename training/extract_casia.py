#!/usr/bin/env python3
import os
import sys
import struct
import argparse
import re
from datetime import datetime

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract CASIA-WebFace dataset from MXNet RecordIO (.rec/.idx/.lst) to folder-per-identity JPEG format."
    )
    parser.add_argument(
        "--rec-path", 
        type=str, 
        default="./data/casia-webface/train.rec",
        help="Path to the train.rec file"
    )
    parser.add_argument(
        "--idx-path", 
        type=str, 
        default="./data/casia-webface/train.idx",
        help="Path to the train.idx file"
    )
    parser.add_argument(
        "--lst-path", 
        type=str, 
        default="./data/casia-webface/train.lst",
        help="Path to the train.lst file"
    )
    parser.add_argument(
        "--out-dir", 
        type=str, 
        default="./CASIA-Extracted",
        help="Path to the output directory where images will be extracted"
    )
    parser.add_argument(
        "--limit", 
        type=int, 
        default=None,
        help="Limit the number of images to extract (useful for testing/validation)"
    )
    return parser.parse_args()

def build_class_mapping(lst_path):
    """
    Parses the train.lst file and builds a mapping from class ID to original directory name.
    """
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Parsing {lst_path} to build class mapping...")
    class_to_dir = {}
    
    if not os.path.exists(lst_path):
        print(f"Error: .lst file not found at {lst_path}")
        sys.exit(1)
        
    with open(lst_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                class_id = int(parts[2])
                path = parts[1]
                # Extract the identity folder name (the digits between slashes before the filename)
                match = re.search(r"/(\d+)/\d+\.jpg$", path)
                if match:
                    folder = match.group(1)
                    class_to_dir[class_id] = folder
                    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Successfully mapped {len(class_to_dir)} classes.")
    return class_to_dir

def extract_dataset(rec_path, idx_path, lst_path, out_dir, limit=None):
    # Ensure output directory exists
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Build class mapping
    class_to_dir = build_class_mapping(lst_path)
    
    # 2. Read idx file to get record offsets
    if not os.path.exists(idx_path):
        print(f"Error: .idx file not found at {idx_path}")
        sys.exit(1)
        
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Reading record offsets from {idx_path}...")
    offsets = []
    with open(idx_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                key = int(parts[0])
                offset = int(parts[1])
                offsets.append((key, offset))
                
    total_records = len(offsets)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Found {total_records} records in index file.")
    
    if not os.path.exists(rec_path):
        print(f"Error: .rec file not found at {rec_path}")
        sys.exit(1)
        
    # 3. Read and extract images
    # We maintain a counter of images saved per identity directory to name them sequentially
    dir_image_counters = {}
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting extraction to {out_dir}...")
    
    extracted_count = 0
    skipped_count = 0
    
    _IR_FORMAT = 'IfQQ'
    _IR_SIZE = struct.calcsize(_IR_FORMAT)
    
    start_time = datetime.now()
    
    with open(rec_path, "rb") as f_rec:
        for key, offset in offsets:
            if limit is not None and extracted_count >= limit:
                break
                
            f_rec.seek(offset)
            
            # Read RecordIO Header (8 bytes: magic + lrecord)
            header_bytes = f_rec.read(8)
            if len(header_bytes) < 8:
                break
                
            magic, lrecord = struct.unpack('<II', header_bytes)
            
            # Verify Magic Number (0xced7230a)
            if magic != 0xced7230a:
                # Skip non-RecordIO headers or padding
                continue
                
            # Decode flag and length
            # cflag = lrecord >> 29
            length = lrecord & ((1 << 29) - 1)
            
            # Read payload
            payload = f_rec.read(length)
            
            if len(payload) < _IR_SIZE:
                continue
                
            # Unpack Image Record Header
            ir_flag, ir_label, ir_id, ir_id2 = struct.unpack(_IR_FORMAT, payload[:_IR_SIZE])
            
            # Determine starting byte of the image
            data_idx = _IR_SIZE
            if ir_flag > 0:
                data_idx += ir_flag * 4
                
            image_bytes = payload[data_idx:]
            
            # Verify it's a JPEG
            if not image_bytes.startswith(b'\xff\xd8'):
                # This is likely a metadata record (e.g. at the end of the file)
                skipped_count += 1
                continue
                
            # Determine output path
            class_id = int(ir_label)
            if class_id not in class_to_dir:
                # Fallback if class mapping is missing
                dir_name = f"unknown_{class_id:06d}"
            else:
                dir_name = class_to_dir[class_id]
                
            # Increment image counter for this directory
            counter = dir_image_counters.get(dir_name, 0) + 1
            dir_image_counters[dir_name] = counter
            
            # Target output file path
            dest_dir = os.path.join(out_dir, dir_name)
            if counter == 1:
                os.makedirs(dest_dir, exist_ok=True)
                
            dest_file = os.path.join(dest_dir, f"{counter:06d}.jpg")
            
            # Write JPEG image
            with open(dest_file, "wb") as f_out:
                f_out.write(image_bytes)
                
            extracted_count += 1
            
            if extracted_count % 20000 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                rate = extracted_count / elapsed if elapsed > 0 else 0
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Extracted {extracted_count:,} images... ({rate:.1f} imgs/sec)")
                
    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Extraction completed!")
    print(f"Successfully extracted: {extracted_count:,} images")
    print(f"Skipped non-image records: {skipped_count:,}")
    print(f"Total time taken: {elapsed:.2f} seconds")
    print(f"Average speed: {extracted_count / elapsed:.1f} images/second" if elapsed > 0 else "")

if __name__ == "__main__":
    args = parse_args()
    extract_dataset(
        rec_path=args.rec_path,
        idx_path=args.idx_path,
        lst_path=args.lst_path,
        out_dir=args.out_dir,
        limit=args.limit
    )
