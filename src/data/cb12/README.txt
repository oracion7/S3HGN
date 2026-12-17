CB12 dataset placeholder
=======================

The third benchmark dataset used in the paper (CB12, the CareerBuilder
job-application data from Kaggle) is NOT shipped with this repository.

To use it:

1. Download the CareerBuilder job applications data from Kaggle
   (https://www.kaggle.com/c/job-recommendation).
2. Build a file named `ratings.txt` inside this directory, one interaction
   per line, space-separated:

       <user_id> <item_id> <rating>

   where `user_id` is a job seeker, `item_id` is a job posting, and
   `rating` may be any positive value (it is binarized to 1.0 by the
   dataloader).
3. Run:  python main.py --model S3HGN --dataset cb12

Note: the 'cb12' branch of `src/dataloader.py` expects exactly this
`user item rating` format. Adjust the file to this format if your raw
download differs.
