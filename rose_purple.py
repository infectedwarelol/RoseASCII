import rose

rose.apply_theme(
    text="purple rose ",
    base_colors=(0x12031F, 0x34085A, 0x7A1FB0, 0xB46AE8, 0xEEDCFF),
    middle_colors=(0x16042A, 0x45107A, 0x9B3BE0, 0xC88CFF, 0xF3E6FF),
    tip_colors=(0x1E0630, 0x5A1A8A, 0xB45AF0, 0xE0A8FF, 0xFFF0FF),
    haze_color=0x220A3A,
    particle_tint=0xE6D0FF,
)

if __name__ == "__main__":
    rose.main()
