import rose

rose.apply_theme(
    text="white rose ",
    base_colors=(0x14141C, 0x3C3C4A, 0x9A9AAE, 0xDADAE6, 0xFFFFFF),
    middle_colors=(0x18181E, 0x4A4A52, 0xB4B4BC, 0xE8E8EE, 0xFFFFFF),
    tip_colors=(0x1C1A18, 0x56524C, 0xC8C2B8, 0xF2EEE6, 0xFFFFFF),
    haze_color=0x1E1E26,
    particle_tint=0xFFFFFF,
)

if __name__ == "__main__":
    rose.main()
