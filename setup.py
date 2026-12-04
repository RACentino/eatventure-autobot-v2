from setuptools import find_packages, setup

setup(
    packages=[*find_packages("src"), "eatventure_autobot.assets"],
    package_dir={"": "src", "eatventure_autobot.assets": "assets"},
    package_data={"eatventure_autobot.assets": ["*.png"]},
)
