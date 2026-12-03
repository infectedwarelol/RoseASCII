import rose

rose.apply_theme(
    text="midnight rose ",
    base_colors=(0x04031A, 0x0E0C46, 0x24208A, 0x4A44C8, 0xB8B4FF),
    middle_colors=(0x08041E, 0x1E0E56, 0x4422A0, 0x7A50DC, 0xD8C8FF),
    tip_colors=(0x0C0420, 0x2C0E5E, 0x6224A8, 0x9C5AE6, 0xE8D8FF),
    haze_color=0x120A30,
    particle_tint=0xC8C0FF,
)

if __name__ == "__main__":
    rose.main()
