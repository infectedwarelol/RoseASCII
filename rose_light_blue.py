import rose

rose.apply_theme(
    text="blue rose ",
    base_colors=(0x041428, 0x0C3A66, 0x2A86C8, 0x7CC4F0, 0xE4F6FF),
    middle_colors=(0x06182C, 0x124A7A, 0x3AA0E0, 0x96D6FF, 0xEEFAFF),
    tip_colors=(0x08202E, 0x1A5A80, 0x50B8E8, 0xB0E6FF, 0xF6FDFF),
    haze_color=0x0A2236,
    particle_tint=0xD8F0FF,
)

if __name__ == "__main__":
    rose.main()
