# 在load_colmap_scene函数的camera_list构建后，test/train划分前插入：

# 读取test.txt（如果存在）
test_file = source_path / "test_budget.txt"
if test_file.exists():
    test_names = set(line.strip() for line in open(test_file) if line.strip())
    train_cameras = [cam for cam in camera_list if cam.image_name not in test_names]
    test_cameras = [cam for cam in camera_list if cam.image_name in test_names]
    print(f"  Using test_budget.txt: {len(test_cameras)} test, {len(train_cameras)} train")
else:
    # LLFF划分
    train_cameras = [cam for i, cam in enumerate(camera_list) if i % test_every != 0]
    test_cameras = [cam for i, cam in enumerate(camera_list) if i % test_every == 0]
