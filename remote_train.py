import subprocess
import os

def main():
    print("==================================================")
    print("    Khaleeji-FinLLM Remote SSH Training Script    ")
    print("==================================================")
    
    remote_host = "root@YOUR_GPU_IP_HERE"  # Use your AMD Cloud instance IP
    remote_dir = "/root/gulf_llm_model"


    # Identity file
    id_file = r"e:\gulf llm model\gpu_ssh_key"

    # 1. Create target folder on remote
    print(f"[*] Creating remote directory {remote_dir}...")
    if not os.path.exists(id_file):
        print(f"[!] SSH key not found at: {id_file}")
        print("    Generate one with: ssh-keygen -t ed25519 -f %USERPROFILE%\\.ssh\\khaleeji_key")
        print("    Then copy it to the server with: ssh-copy-id -i khaleeji_key.pub root@165.245.130.129")
        return

    ssh_opts = ["-o", "StrictHostKeyChecking=no", "-o", "PreferredAuthentications=publickey", "-o", "BatchMode=yes", "-i", id_file]

    try:
        subprocess.run(["ssh"] + ssh_opts + [remote_host, f"mkdir -p {remote_dir}"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"[!] Error connecting via SSH: {e}")
        return
        
    # 2. Package and Upload scripts in ONE connection (Prevents Firewall Timeouts)
    print("[*] Packaging scripts for single-connection upload...")
    scripts = [
        r"e:\gulf llm model\fine_tune.py",
        r"e:\gulf llm model\merge_lora.py",
        r"e:\gulf llm model\setup_and_train.sh",
        r"e:\gulf llm model\app.py",
        r"e:\gulf llm model\requirements.txt"
    ]
    import zipfile
    zip_path = "scripts_package.zip"
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for file in scripts:
            if os.path.exists(file):
                zipf.write(file, os.path.basename(file))
    
    try:
        print(f"[*] Uploading scripts package ({zip_path})...")
        subprocess.run(["scp"] + ssh_opts + [zip_path, f"{remote_host}:{remote_dir}/"], check=True)
        
        print("[*] Extracting scripts on remote...")
        extract_cmd = f"cd {remote_dir} && apt-get update && apt-get install -y unzip && unzip -o {zip_path} && rm {zip_path}"
        subprocess.run(["ssh"] + ssh_opts + [remote_host, extract_cmd], check=True)
        os.remove(zip_path) # Clean up local zip
    except subprocess.CalledProcessError as e:
        print(f"[!] Error during script upload/extraction: {e}")
        return

    # 3. Check and upload dataset
    dataset = r"e:\gulf llm model\datasets\khaleeji_bilingual_500k.jsonl"
    dataset_name = os.path.basename(dataset)
    
    print(f"[*] Checking if dataset {dataset_name} exists on remote...")
    check_cmd = f"ls {remote_dir}/{dataset_name}"
    result = subprocess.run(["ssh"] + ssh_opts + [remote_host, check_cmd], capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"[+] Dataset {dataset_name} already exists on cloud. Skipping upload.")
    else:
        if os.path.exists(dataset):
            print(f"[*] Dataset missing. Uploading {dataset_name} (315MB)...")
            subprocess.run(["scp"] + ssh_opts + [dataset, f"{remote_host}:{remote_dir}/"], check=True)
        else:
            print(f"[!] Local dataset not found at {dataset}")
            return
            
    # 4. Execute setup and train
    print("[*] Starting PERSISTENT training sequence on cloud...")
    try:
        cmd = f"cd {remote_dir} && chmod +x setup_and_train.sh && nohup ./setup_and_train.sh > {remote_dir}/persistent_training.log 2>&1 &"
        subprocess.run(["ssh"] + ssh_opts + [remote_host, cmd], check=True)
        print("[+] SUCCESS: Training started in the background on the cloud.")
        print(f"[+] View logs with: ssh {remote_host} 'tail -f {remote_dir}/persistent_training.log'")
    except subprocess.CalledProcessError as e:
        print(f"[!] Error occurred during remote training: {e}")

if __name__ == "__main__":
    main()
