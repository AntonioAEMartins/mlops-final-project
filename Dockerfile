FROM public.ecr.aws/lambda/python:3.12

# Copy requirements.txt
COPY requirements.txt ${LAMBDA_TASK_ROOT}

# Copy the source code
COPY src/model.py ${LAMBDA_TASK_ROOT}
COPY src/predict.py ${LAMBDA_TASK_ROOT}

# Copy the model
COPY models/valuation_model.pkl ${LAMBDA_TASK_ROOT}

# Copy the encoders
COPY models/city_ohe_model.pkl ${LAMBDA_TASK_ROOT}
COPY models/country_ohe_model.pkl ${LAMBDA_TASK_ROOT}
COPY models/industry_mlb_model.pkl ${LAMBDA_TASK_ROOT}
COPY models/investors_mlb_model.pkl ${LAMBDA_TASK_ROOT}

# Install system dependencies using dnf
RUN dnf install -y libstdc++ cmake gcc-c++ && \
    dnf clean all && \
    rm -rf /var/cache/dnf

# Install the specified packages
RUN pip install -r requirements.txt

# Ensure correct permissions for all files in the /var/task/ directory
RUN chmod -R 755 ${LAMBDA_TASK_ROOT}

# Set the CMD to your handler (could also be done as a parameter override outside of the Dockerfile)
CMD [ "predict.predict" ]
